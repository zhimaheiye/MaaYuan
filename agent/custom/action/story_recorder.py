"""Record story screenshots and a text-only Wiki draft for proofreading."""

import json
import re
import time
from datetime import datetime
from pathlib import Path

import cv2

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition
from utils import logger


ROOT = Path(__file__).resolve().parents[3]
FRAME_NODE = "剧情录入-识别帧"


def ordered_text(rows):
    # Group slightly different OCR top edges into the same text line.
    lines = []
    for row in sorted(rows, key=lambda r: r["box"][1]):
        if not lines or abs(row["box"][1] - lines[-1][0]["box"][1]) > 14:
            lines.append([])
        lines[-1].append(row)
    return "".join(r["text"] for line in lines for r in sorted(line, key=lambda r: r["box"][0]))


def wiki_text(text):
    # Draft punctuation only; original OCR is always retained in frames.jsonl.
    text = re.sub(r"(?:[.·]{3})+", lambda m: "…" * (len(m[0]) // 3), text.strip())
    text = text.replace("?", "？").replace("!", "！")
    return text.replace("{{", "&#123;&#123;").replace("}}", "&#125;&#125;").replace("|", "{{!}}")


def has_black_background(frame):
    return max(cv2.mean(frame[220:760:8, 160:560:8])[:3]) < 12


def has_dialogue_outline(frame):
    # Horizontal rules of the light and dark panels stay at the same height.
    # Read their middle sections to avoid decorations at either end.
    gray = cv2.cvtColor(frame[836:989, 210:510], cv2.COLOR_BGR2GRAY)
    for band in (gray[:8], gray[-8:]):
        contrast = cv2.absdiff(band[1:], band[:-1])
        if (contrast >= 18).mean(axis=1).max() < 0.7:
            return False
    return True


def short_signature(frame):
    # OCR detection can miss a lone 我 or three spaced question marks.
    # Check the gold strokes only inside the fixed signature strip.
    gold = cv2.inRange(frame[804:835], (118, 190, 225), (198, 243, 255))
    if 75 <= cv2.countNonZero(gold[:, 191:218]) <= 190 and not gold[:, 218:235].any():
        return "我"
    marks = [gold[:, x : x + 26] for x in (448, 474, 500)]
    if all(15 <= cv2.countNonZero(mark) <= 55 and not mark[:, 17:24].any() for mark in marks):
        return "？？？"
    return ""


def has_play_control(frame):
    # The gold play triangle has one vertical edge and a narrow right tip.
    gold = cv2.inRange(frame[1010:1033, 614:635], (118, 190, 225), (198, 243, 255))
    return (
        gold[:, :5].astype(bool).sum(axis=0).max() >= 12 and gold[8:16, 15:].any() and not gold[:5, 15:].any()
    )


def has_narration_caption(frame, rows):
    for row in rows:
        x, y, w, h = row["box"]
        # A surviving fragment or later line can identify the narration strip.
        if not (40 <= x <= 260 and 840 <= y <= 960 and 14 <= h <= 50 and row["score"] >= 0.45):
            continue
        line = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
        # Narration starts here in pale text over a dimmed strip.
        brightness = line.mean()
        if brightness < 150 and line.max() >= max(155, brightness + 45):
            return True
    return False


def leading_ellipsis(frame, left=False):
    # Look for evenly spaced dots of either polarity on the first text line.
    offset = 187 if left else 63
    gray = cv2.cvtColor(frame[862:882, offset:665], cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    operation = cv2.MORPH_BLACKHAT if gray[:, :60].mean() > 150 else cv2.MORPH_TOPHAT
    highlights = cv2.morphologyEx(gray, operation, kernel)
    _, mask = cv2.threshold(highlights, 26, 255, cv2.THRESH_BINARY)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    dots = sorted(
        (x, y)
        for (_, _, w, h, area), (x, y) in zip(stats[1:], centers[1:])
        if 2 <= w <= 5 and 2 <= h <= 5 and 5 <= area <= 20 and 6 <= y <= 13
    )
    for start, baseline in dots:
        if not 7 <= start <= 14:
            continue
        count = 1
        while any(abs(x - (start + count * (25 / 3))) <= 1.5 and abs(y - baseline) <= 1 for x, y in dots):
            count += 1
        if count >= 6 and count % 3 == 0:
            return "…" * (count // 3)
    return ""


@AgentServer.custom_recognition("StoryFrame")
class StoryFrame(CustomRecognition):
    def match_choices(self, context, frame):
        right = context.run_recognition("剧情录入-选项右沿", frame)
        if not right or not right.hit:
            return None
        left = context.run_recognition("剧情录入-选项左沿", frame)
        left_edges = left.filtered_results if left and left.hit else []
        right_edges = sorted(right.filtered_results, key=lambda r: r.box[1])
        options = []
        for edge in right_edges:
            y = edge.box[1]
            box = [100, y - 14, 520, 58]
            node = "剧情录入-选项文字"
            reading = context.run_recognition(node, frame, {node: {"roi": [145, y - 7, 430, 44]}})
            text = reading.best_result.text.strip() if reading and reading.hit else ""
            options.append({"index": len(options) + 1, "text": text, "box": box})
        # The two ornaments have a fixed vertical offset on the same button.
        complete = (
            len(right_edges) >= 2
            and len(left_edges) == len(right_edges)
            and all(
                abs(le.box[1] + 18 - right_edge.box[1]) <= 6
                for le, right_edge in zip(sorted(left_edges, key=lambda r: r.box[1]), right_edges)
            )
            and all(b["box"][1] - a["box"][1] >= 65 for a, b in zip(options, options[1:]))
        )
        history = context.run_recognition("剧情录入-回顾遮罩", frame)
        history_open = bool(history and history.hit)
        return {
            "in_story": not history_open,
            "history_open": history_open,
            "has_dialog_box": False,
            "kind": "分支",
            "speaker": "",
            "text_raw": "",
            "ocr": [],
            "location": "",
            "draft": "",
            "warnings": [] if complete else ["分支选项边缘未完整匹配"],
            "branch_options": options,
            "branch_confirmed": complete,
        }

    def analyze(self, context, argv):
        frame = argv.image
        if frame.shape[:2] != (1280, 720):
            return None
        choices = self.match_choices(context, frame)
        if choices is not None:
            return self.AnalyzeResult(box=(0, 0, 720, 1280), detail=choices)
        has_dialog_box = has_dialogue_outline(frame)
        black_dialogue = has_dialog_box and has_black_background(frame)
        detail = context.run_recognition("剧情录入-OCR", frame)
        rows = [
            {"text": r.text, "score": float(r.score), "box": list(r.box)}
            for r in (detail.all_results if detail else [])
            if getattr(r, "text", "").strip()
        ]
        names = [
            r
            for r in rows
            if 785 <= r["box"][1] < 840
            and 165 <= r["box"][0] < 660
            and r["box"][3] >= 15
            and r["score"] >= 0.6
        ]
        speaker = ordered_text(names).strip().replace("?", "？")
        if has_dialog_box:
            signature = short_signature(frame)
            if signature and (not speaker or (signature == "我" and names[0]["box"][0] < 220)):
                speaker = signature
        left = speaker == "我"
        body = [
            r
            for r in rows
            if 840 <= r["box"][1] < 985
            and (not black_dialogue or r["box"][3] >= 12)
            and (r["box"][0] >= 175 if left else r["box"][0] < (520 if speaker else 680))
        ]
        text = ordered_text(body)
        has_body = any(r["box"][3] >= 15 and r["score"] >= 0.6 for r in body)
        ellipsis = ""
        if (not speaker or has_dialog_box) and not text.strip("…·.。 "):
            ellipsis = leading_ellipsis(frame, left)
        if ellipsis:
            text = ellipsis
        elif (
            not speaker
            and text
            and not text.startswith(("…", ".", "·"))
            and min(r["box"][0] for r in body) >= 108
        ):
            text = leading_ellipsis(frame, left) + text
        in_story = bool(
            has_dialog_box
            or (speaker and has_body)
            or has_narration_caption(frame, body)
            or ellipsis
            or has_play_control(frame)
        )
        history = context.run_recognition("剧情录入-回顾遮罩", frame) if in_story else None
        history_open = bool(history and history.hit)
        in_story = in_story and not history_open
        warnings = []
        location = ordered_text(
            [
                r
                for r in rows
                if 195 <= r["box"][1] < 290 and r["box"][0] >= 380 and not re.search("跳过|跳過", r["text"])
            ]
        )
        kind = "对话" if speaker else ("心理" if has_dialog_box else "旁白")
        if not text:
            warnings.append("正文 OCR 为空，必须查看截图（可能是省略号）")
        draft = []
        if in_story and location:
            draft.append("{{旁白|" + wiki_text(location) + "}}")
        if in_story and (text or speaker):
            if speaker:
                body_text = wiki_text(text) if text else "<!-- OCR 为空，请对照截图补录 -->"
                draft.append("{{对话|" + wiki_text(speaker) + "|" + body_text + "}}")
            else:
                draft.append("{{旁白|" + ("心理|" if kind == "心理" else "") + wiki_text(text) + "}}")
        result = {
            "in_story": in_story,
            "history_open": history_open,
            "has_dialog_box": has_dialog_box,
            "kind": kind,
            "speaker": speaker,
            "text_raw": text,
            "location": location,
            "ocr": rows,
            "warnings": warnings,
            "draft": "\n".join(draft),
        }
        # Also return unknown/end screens so their screenshots and OCR are retained.
        return self.AnalyzeResult(box=(0, 0, 720, 1280), detail=result)


@AgentServer.custom_action("StoryRecorder")
class StoryRecorder(CustomAction):
    def run(self, context, argv):
        folder = None
        count = 0
        reason = "完成"
        failed = False

        def pause(seconds):
            until = time.monotonic() + seconds
            while time.monotonic() < until:
                if context.tasker.stopping:
                    raise InterruptedError("用户停止")
                time.sleep(min(0.2, max(0, until - time.monotonic())))

        def capture(filename):
            job = context.tasker.controller.post_screencap().wait()
            image = job.get() if job.succeeded else None
            if image is None:
                raise RuntimeError("截图失败，停止推进")
            ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise RuntimeError("截图编码失败，停止推进")
            encoded.tofile(folder / filename)
            return image

        try:
            settings = context.get_node_data("剧情录入-设置")["attach"]
            wait = float(settings["wait_seconds"])
            branch_option = int(context.get_node_data("剧情录入-分支设置")["attach"]["option"])
            if not 1 <= wait <= 60:
                raise ValueError("等待需为 1–60 秒")
            if branch_option not in (0, 1, 2):
                raise ValueError("分支设置需为手动、第一项或第二项")
            destination = ROOT / "story-recordings" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            destination.mkdir(parents=True)
            folder = destination
            (folder / "transitions").mkdir()
            logger.info(f"剧情录入：先保存当前屏；输出 {folder}")
            previous = None
            previous_image = None
            previous_branch = False
            unchanged_after_clicks = 0
            while True:
                if context.tasker.stopping:
                    raise InterruptedError("用户停止")
                index = count + 1
                # Keep a few early frames for short captions and checking stalled advances.
                started = time.monotonic()
                transitions = []
                unchanged = previous_image is not None
                while time.monotonic() - started < min(3.0, wait):
                    tick = time.monotonic()
                    shot = f"transitions/{index:04}-{len(transitions):03}.png"
                    sample_image = capture(shot)
                    if unchanged:
                        unchanged = (
                            sample_image.shape == previous_image.shape
                            and cv2.norm(sample_image, previous_image, cv2.NORM_INF) == 0
                        )
                    transitions.append(
                        {
                            "screenshot": shot,
                            "capture_started_seconds": round(tick - started, 3),
                            "seconds": round(time.monotonic() - started, 3),
                        }
                    )
                    pause(max(0, 1.0 - (time.monotonic() - tick)))
                pause(max(0, wait - (time.monotonic() - started)))
                for attempt in range(2):
                    filename = f"{index:04}.png" if not attempt else f"transitions/{index:04}-recheck.png"
                    image = capture(filename)
                    if unchanged:
                        unchanged = (
                            image.shape == previous_image.shape
                            and cv2.norm(image, previous_image, cv2.NORM_INF) == 0
                        )
                    captured_at = datetime.now().isoformat(timespec="milliseconds")
                    count = index
                    result = context.run_recognition(FRAME_NODE, image)
                    if not result or not result.hit:
                        raise RuntimeError("无法识别当前布局，截图已保存；第一版只适配 720×1280")
                    data = result.best_result.detail
                    if isinstance(data, str):
                        data = json.loads(data)
                    if data["in_story"] or data["history_open"] or attempt:
                        break
                    pause(1.5)
                unchanged_after_clicks = unchanged_after_clicks + 1 if unchanged else 0
                data.update(index=index, screenshot=filename, captured_at=captured_at)
                data["unchanged_after_clicks"] = unchanged_after_clicks
                data["transition_frames"] = transitions
                branch_stop = ""
                if data["kind"] == "分支" and data["in_story"]:
                    options = data["branch_options"]
                    data.update(requested_option=branch_option or None, selected_option=None)
                    if previous_branch:
                        branch_stop = "点击后仍是选项页，保留现场后停止"
                    elif not data["branch_confirmed"] or branch_option > len(options):
                        branch_stop = "未确认完整选项或目标项不存在，保留现场后停止"
                    elif not branch_option:
                        branch_stop = "已保存分支选项，等待手动选择"
                    elif context.tasker.stopping:
                        branch_stop = "用户停止"
                    else:
                        x, y, w, h = options[branch_option - 1]["box"]
                        node = "剧情录入-点击选项"
                        action = context.run_action(
                            node, (x, y, w, h), "", {node: {"target": [x + w // 2, y + h // 2]}}
                        )
                        if action and action.success:
                            data["selected_option"] = branch_option
                        else:
                            branch_stop = "分支点击失败，保留现场后停止"
                            failed = True
                    data["draft"] = (
                        "<!-- 分支选项："
                        + "；".join(
                            f"{item['index']}. {wiki_text(item['text']).replace('--', '——') or '待核对'}"
                            for item in options
                        )
                        + f"；点击：{data['selected_option'] or '未执行'} -->"
                    )
                    previous_branch = True
                else:
                    previous_branch = False
                # Preserve consecutive identical dialogue screens for later review.
                key = (data["speaker"], data["text_raw"])
                data["same_as_previous"] = key == previous
                with (folder / "frames.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(data, ensure_ascii=False) + "\n")
                with (folder / "draft.wiki.txt").open("a", encoding="utf-8") as stream:
                    stream.write(f"<!-- 屏 {index:04}：{filename}，OCR 草稿待复核 -->\n")
                    stream.write((data["draft"] or "<!-- OCR 为空，请根据截图补录 -->") + "\n")
                logger.info(f"剧情第 {index} 屏：{data['speaker'] or data['kind']}")
                if not data["in_story"]:
                    reason = (
                        "打开了剧情回顾，保留现场后停止"
                        if data["history_open"]
                        else "未确认剧情版式，保留现场后停止"
                    )
                    break
                if branch_stop:
                    reason = branch_stop
                    break
                if unchanged_after_clicks >= 3:
                    reason = "连续三次点击后截图完全相同，保留现场后停止，请检查是否卡住"
                    break
                previous = key
                previous_image = image.copy()
                if data["kind"] == "分支":
                    logger.info(f"剧情分支：点击第 {data['selected_option']} 项")
                    continue
                if context.tasker.stopping:
                    raise InterruptedError("用户停止")
                action = context.run_action("剧情录入-点空白", (0, 0, 0, 0), "", {})
                if not action or not action.success:
                    raise RuntimeError("点击失败，停止推进")
        except InterruptedError:
            reason = "用户停止"
        except Exception as exc:
            reason = str(exc)
            failed = True
            logger.exception(f"剧情录入停止：{reason}")
        finally:
            if folder:
                (folder / "summary.json").write_text(
                    json.dumps(
                        {
                            "screenshots": count,
                            "reason": reason,
                            "failed": failed,
                            "review_required": True,
                            "format": "story-text-v1",
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                logger.info(f"剧情录入结束：{reason}。截图及草稿：{folder}")
        return self.RunResult(success=not failed)
