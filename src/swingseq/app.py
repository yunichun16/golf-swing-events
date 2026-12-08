"""Web demo: give it a video of one golf swing, get back the 8 key frames.

    uv run swingseq-demo
"""

from __future__ import annotations

import argparse
import json
import re
from functools import partial
import tempfile
from pathlib import Path

import cv2
import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analyze import ordered_events, probs_full
from .crop import golfer_crop
from .data import EVENT_NAMES, NUM_EVENTS, frames_to_tensor, load_annotations
from .evaluate import load_checkpoint, pick_device, tolerance

SIZE = 160  # the model's input size
MAX_FRAMES = 900  # about 30 s at 30 fps; keeps memory in check
PAD_COLOUR = (124, 116, 104)  # ImageNet mean in RGB, the padding GolfDB uses

_state: dict = {}


def to_model_frame(frame_rgb: np.ndarray) -> np.ndarray:
    """Resize so the longer side is 160, then pad to 160x160 (as in GolfDB's preprocessing)."""
    h, w = frame_rgb.shape[:2]
    ratio = SIZE / max(h, w)
    resized = cv2.resize(frame_rgb, (max(round(w * ratio), 1), max(round(h * ratio), 1)))
    dh, dw = SIZE - resized.shape[0], SIZE - resized.shape[1]
    return cv2.copyMakeBorder(
        resized, dh // 2, dh - dh // 2, dw // 2, dw - dw // 2, cv2.BORDER_CONSTANT, value=PAD_COLOUR
    )


def find_crop(path: str, samples: int = 12):
    """Look at a few evenly spaced frames and return (crop box or None, a frame showing the box)."""
    cap = cv2.VideoCapture(path)
    total = int(min(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0, MAX_FRAMES))
    wanted = set(np.linspace(0, max(total - 1, 0), samples).astype(int).tolist())
    frames, i = [], 0
    while i <= max(wanted):
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    if not frames:
        return None, None
    box = golfer_crop(frames, _state["device"])
    shown = frames[0].copy()
    if box is not None:
        thick = max(2, shown.shape[1] // 300)
        cv2.rectangle(shown, box[:2], box[2:], (244, 114, 48), thick)
    return box, shown


def read_small(path: str, box=None) -> tuple[np.ndarray, float]:
    """All frames at model size (cropped to `box` first, if given), plus the frame rate."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while len(frames) < MAX_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if box is not None:
            frame = frame[box[1] : box[3], box[0] : box[2]]
        frames.append(to_model_frame(frame))
    cap.release()
    if len(frames) < NUM_EVENTS:
        raise gr.Error("Could not read enough frames from that video.")
    return np.stack(frames), fps


def read_selected(path: str, wanted: list[int], box=None) -> dict[int, np.ndarray]:
    """The chosen frames at the video's own resolution."""
    cap = cv2.VideoCapture(path)
    out, i, last = {}, 0, max(wanted)
    while i <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            out[i] = frame if box is None else frame[box[1] : box[3], box[0] : box[2]]
        i += 1
    cap.release()
    return out


def probability_plot(probs: np.ndarray, predicted: np.ndarray, truth: list[int] | None):
    fig, ax = plt.subplots(figsize=(9, 3.2))
    colours = plt.cm.tab10(np.arange(NUM_EVENTS))
    for k, name in enumerate(EVENT_NAMES):
        ax.plot(probs[:, k], color=colours[k], lw=1.5, label=name)
        ax.axvline(predicted[k], color=colours[k], lw=0.8, alpha=0.6)
        if truth is not None:
            ax.plot(truth[k], 1.04, marker="v", color=colours[k], ms=6, clip_on=False)
    ax.set_xlim(0, len(probs) - 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Frame")
    ax.set_ylabel("Event probability")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    if truth is not None:
        ax.set_title("Lines: predicted frame.  Triangles: labelled frame.", fontsize=9, pad=12)
    fig.tight_layout()
    return fig


def analyse(path: str, truth_events: list[int] | None = None, box=None):
    """Run the model on one video file -> (gallery items, plot, summary table)."""
    small, fps = read_small(path, box)
    probs = probs_full(_state["model"], frames_to_tensor(small), _state["device"])
    predicted = ordered_events(probs)
    full = read_selected(path, [int(p) for p in predicted], box)

    truth = truth_events[1:-1] if truth_events else None
    tol = tolerance(truth_events) if truth_events else None
    gallery, table = [], []
    for k, name in enumerate(EVENT_NAMES):
        f = int(predicted[k])
        conf = float(probs[f, k])
        gallery.append((full.get(f, small[f]), f"{k + 1}. {name} (frame {f})"))
        row = [name, f, f"{f / fps:.2f}", f"{conf:.0%}"]
        if truth is not None:
            err = f - truth[k]
            row += [truth[k], f"{err:+d}", "yes" if abs(err) <= tol else "no"]
        table.append(row)
    fig = probability_plot(probs, predicted, truth)
    plt.close(fig)
    return gallery, fig, table


def browser_preview(path: Path) -> str | None:
    """GolfDB clips use an old MPEG-4 codec browsers cannot play, so re-encode to H.264.

    Returns None if this machine's OpenCV cannot write H.264; the demo then shows no preview.
    """
    out = Path(tempfile.gettempdir()) / f"swingseq-preview-{path.stem}.mp4"
    if out.exists():
        return str(out)
    cap = cv2.VideoCapture(str(path))
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"avc1"), cap.get(cv2.CAP_PROP_FPS) or 30.0, (SIZE * 2, SIZE * 2))
    if not writer.isOpened():
        return None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(cv2.resize(frame, (SIZE * 2, SIZE * 2), interpolation=cv2.INTER_CUBIC))
    cap.release()
    writer.release()
    return str(out)


def on_upload(video_path, auto_crop):
    if not video_path:
        raise gr.Error("Upload a video first.")
    box, shown, note = None, None, "Auto-crop is off: the whole frame was used."
    if auto_crop:
        try:
            box, shown = find_crop(video_path)
        except Exception as err:  # e.g. detector weights could not be downloaded
            note = f"Auto-crop was skipped ({type(err).__name__}); the whole frame was used."
        else:
            if box is not None:
                note = "Cropped to the golfer (orange box) before finding the key frames."
            else:
                note = "No crop applied: no golfer was found, or the golfer already fills the frame."
    return (*analyse(video_path, box=box), shown, note)


def on_sample(clip_id):
    rec = _state["val"][int(clip_id)]
    path = _state["videos"] / f"{rec['id']}.mp4"
    gallery, fig, table = analyse(str(path), rec["events"])
    hits = sum(r[-1] == "yes" for r in table)
    info = (
        f"Clip {rec['id']}: {rec['club']}, {rec['view']}, "
        f"{'slow motion' if rec['slow'] else 'real time'}. "
        f"{hits} of 8 events within the tolerance of {tolerance(rec['events'])} frame(s)."
    )
    return browser_preview(path), gallery, fig, table, info


# ---- hand-labelling -------------------------------------------------------

LABEL_SIDE = 480  # frames are shown at this size; numbering matches what the model sees
LABEL_DIR = Path("labels")


def label_rows(labels: list) -> list[list]:
    return [[name, "" if v is None else v] for name, v in zip(EVENT_NAMES, labels)]


def load_for_labelling(path):
    """Decode the clip once, frame 0 first, exactly as the model's reader does."""
    if not path:
        raise gr.Error("Upload a video first.")
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while len(frames) < MAX_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        r = LABEL_SIDE / max(h, w)
        frames.append(cv2.cvtColor(cv2.resize(frame, (round(w * r), round(h * r))), cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) < NUM_EVENTS:
        raise gr.Error("Could not read enough frames from that video.")
    _state["label"] = {"path": path, "frames": frames, "fps": fps, "model": None}
    labels = [None] * NUM_EVENTS
    name = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(path).stem).strip("-") or "clip"
    info = f"{len(frames)} frames at {fps:.1f} frames per second. Frame numbers start at 0."
    return gr.update(minimum=0, maximum=len(frames) - 1, value=0, interactive=True), frames[0], labels, label_rows(labels), name, info


def show_frame(i):
    frames = _state.get("label", {}).get("frames")
    return frames[int(i)] if frames else None


def step_frame(delta, i):
    frames = _state.get("label", {}).get("frames") or [None]
    return int(min(max(int(i) + delta, 0), len(frames) - 1))


def mark_event(k, i, labels):
    labels = list(labels)
    labels[k] = int(i)
    return labels, label_rows(labels)


def checked_labels(labels) -> list[int]:
    if "label" not in _state:
        raise gr.Error("Load a video first.")
    if any(v is None for v in labels):
        missing = ", ".join(n for n, v in zip(EVENT_NAMES, labels) if v is None)
        raise gr.Error(f"Still to label: {missing}.")
    if any(b <= a for a, b in zip(labels, labels[1:])):
        raise gr.Error("The events must be in swing order, each on a later frame than the one before.")
    return [int(v) for v in labels]


def compare_with_model(labels, auto_crop):
    """Run the model on the labelled clip and score it against the hand labels."""
    labels = checked_labels(labels)
    lab = _state["label"]
    box = None
    if auto_crop:
        try:
            box, _ = find_crop(lab["path"])
        except Exception:
            box = None
    small, _ = read_small(lab["path"], box)
    probs = probs_full(_state["model"], frames_to_tensor(small), _state["device"])
    predicted = [int(p) for p in ordered_events(probs)]
    tol = tolerance([0, *labels, len(small) - 1])
    rows, hits = [], 0
    for name, mine, model in zip(EVENT_NAMES, labels, predicted):
        ok = abs(model - mine) <= tol
        hits += ok
        rows.append([name, mine, model, f"{model - mine:+d}", "yes" if ok else "no"])
    lab["model"] = {"predicted": predicted, "tolerance": tol, "auto_crop": box is not None}
    return rows, f"{hits} of 8 events within the tolerance of {tol} frame(s), which is set from your Address and Impact labels."


def save_labels(labels, name):
    labels = checked_labels(labels)
    lab = _state["label"]
    name = re.sub(r"[^A-Za-z0-9_-]+", "-", name or "").strip("-")
    if not name:
        raise gr.Error("Give the clip a name.")
    LABEL_DIR.mkdir(exist_ok=True)
    out = LABEL_DIR / f"{name}.json"
    record = {"name": name, "frames": len(lab["frames"]), "fps": round(lab["fps"], 3),
              "event_names": EVENT_NAMES, "events": labels, "model": lab["model"]}
    out.write_text(json.dumps(record, indent=2) + "\n")
    return f"Saved to `{out}`" + ("" if lab["model"] else " (labels only; press Compare first to store the model's answer too).")


def label_tab():
    gr.Markdown(
        "Step through a clip and mark the frame of each event yourself. Label **before** "
        "comparing, so the model's answer does not steer you. Definitions: *Address* last frame "
        "before the club moves; *Toe-up* shaft parallel to the ground going back; *Mid-backswing* "
        "lead arm parallel going back; *Top* club changes direction; *Mid-downswing* lead arm "
        "parallel coming down; *Impact* club meets ball; *Mid-follow-through* shaft parallel after "
        "impact; *Finish* last frame before the final pose relaxes."
    )
    labels = gr.State([None] * NUM_EVENTS)
    with gr.Row():
        with gr.Column(scale=1):
            video = gr.Video(label="Swing video", height=220)
            load = gr.Button("Load for labelling", variant="primary")
            info = gr.Markdown()
            table = gr.Dataframe(headers=["Event", "Your frame"], value=label_rows([None] * NUM_EVENTS), interactive=False)
        with gr.Column(scale=2):
            frame = gr.Image(label="Current frame", height=440, interactive=False)
            slider = gr.Slider(0, 1, value=0, step=1, label="Frame", interactive=False)
            with gr.Row():
                steps = [(gr.Button(text, size="sm", min_width=50), d) for text, d in
                         (("-10", -10), ("-1", -1), ("+1", 1), ("+10", 10))]
            gr.Markdown("Mark the current frame as:")
            with gr.Row():
                marks = [gr.Button(n, size="sm", min_width=50) for n in EVENT_NAMES[:4]]
            with gr.Row():
                marks += [gr.Button(n, size="sm", min_width=50) for n in EVENT_NAMES[4:]]
    with gr.Row():
        auto_crop = gr.Checkbox(value=True, label="Auto-crop around the golfer")
        compare = gr.Button("Compare with model")
        name = gr.Textbox(label="Clip name", scale=2)
        save = gr.Button("Save labels")
    result = gr.Markdown()
    scored = gr.Dataframe(headers=["Event", "Yours", "Model", "Error (frames)", "Within tolerance"], interactive=False)

    load.click(load_for_labelling, video, [slider, frame, labels, table, name, info])
    slider.change(show_frame, slider, frame, show_progress="hidden")
    for button, delta in steps:
        button.click(partial(step_frame, delta), slider, slider, show_progress="hidden")
    for k, button in enumerate(marks):
        button.click(partial(mark_event, k), [slider, labels], [labels, table], show_progress="hidden")
    compare.click(compare_with_model, [labels, auto_crop], [scored, result])
    save.click(save_labels, [labels, name], result)


def build() -> gr.Blocks:
    with gr.Blocks(title="Golf swing key frames") as demo:
        gr.Markdown(
            "# Golf swing key frames\n"
            "A MobileNetV2 + motion stream + bi-LSTM model, fine-tuned on GolfDB, finds the "
            "8 standard events of a swing."
        )
        with gr.Tab("Your video"):
            gr.Markdown(
                "Upload a clip of **one swing**, trimmed to start shortly before the golfer "
                "moves and end at the finish. With auto-crop on, the golfer is found and cropped "
                "for you; the camera should stay still. "
                f"Only the first {MAX_FRAMES} frames are used."
            )
            with gr.Row():
                video = gr.Video(label="Swing video", height=320)
                with gr.Column():
                    auto_crop = gr.Checkbox(value=True, label="Auto-crop around the golfer")
                    run = gr.Button("Find key frames", variant="primary")
                    crop_note = gr.Markdown()
                    up_table = gr.Dataframe(
                        headers=["Event", "Frame", "Time (s)", "Peak probability"], interactive=False
                    )
            up_gallery = gr.Gallery(label="Key frames", columns=4, height="auto", object_fit="contain")
            up_plot = gr.Plot(label="Event probabilities over time")
            crop_view = gr.Image(label="What the model looked at", height=260, interactive=False)
            run.click(on_upload, [video, auto_crop], [up_gallery, up_plot, up_table, crop_view, crop_note])

        with gr.Tab("Label a video"):
            label_tab()

        if _state.get("val"):
            with gr.Tab("GolfDB validation clips"):
                gr.Markdown(
                    "Clips the model did not train on (split 1), with the human labels for comparison."
                )
                with gr.Row():
                    with gr.Column():
                        clip = gr.Dropdown(
                            choices=[
                                (f"{r['id']}: {r['club']}, {r['view']}{', slow' if r['slow'] else ''}", str(r["id"]))
                                for r in _state["val"].values()
                            ],
                            label="Clip",
                        )
                        go = gr.Button("Find key frames", variant="primary")
                        info = gr.Markdown()
                    preview = gr.Video(label="Clip", height=320)
                s_table = gr.Dataframe(
                    headers=["Event", "Predicted", "Time (s)", "Peak probability", "Labelled", "Error", "Within tolerance"],
                    interactive=False,
                )
                s_gallery = gr.Gallery(label="Predicted key frames", columns=4, height="auto", object_fit="contain")
                s_plot = gr.Plot(label="Event probabilities over time")
                go.click(on_sample, clip, [preview, s_gallery, s_plot, s_table, info])
    return demo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="weights/swingnet-motion.pt")
    p.add_argument("--annotations", default="data/annotations.json")
    p.add_argument("--videos", default="data/videos_160")
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    _state["device"] = pick_device()
    _state["model"] = load_checkpoint(args.checkpoint, _state["device"])
    _state["videos"] = Path(args.videos)
    if Path(args.annotations).exists() and _state["videos"].exists():
        _state["val"] = {r["id"]: r for r in load_annotations(args.annotations) if r["split"] == args.split}
    build().launch(server_port=args.port, allowed_paths=[tempfile.gettempdir()])


if __name__ == "__main__":
    main()
