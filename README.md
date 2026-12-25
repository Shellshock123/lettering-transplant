# Lettering Transplant

Moves the English lettering from black-and-white manga scans onto the pages of the colour edition.

Both editions contain the same drawing, so the program lines the pages up, finds the speech bubbles and copies only the English lettering. No AI draws or repaints anything.

It is one Python file with a window and a command line.

## What it does

- Matches each colour page to its English page by itself, including double-page spreads
- Wipes the Japanese inside the speech bubbles, then places and centres the English
- Saves JPEG, layered PSD (white background / cleaned page / English text), or both
- Saves each JPEG with the same compression settings as its colour page
- `flatten` turns hand-edited PSDs back into JPEGs

## Install

Python 3.10 or newer.

```
pip install opencv-python-headless numpy pillow
pip install psd-tools
```

`psd-tools` is only needed for PSD.

## Use

Open the window:

```
python lettering_transplant.py
```

Do a whole series from the command line (Windows):

```
python lettering_transplant.py auto ^
    --color "C:\manga\colour" --color-glob "*Clean" ^
    --english "C:\manga\english" --english-glob "vol *" ^
    --out "C:\manga\finished" --format both
```

Turn edited PSDs into JPEGs, saved in `C:\manga\finished - Jpeg`:

```
python lettering_transplant.py flatten --out "C:\manga\finished"
```

Every option: `python lettering_transplant.py auto --help`

Running again overwrites pages already in the output folder. Add `--skip-existing` to keep them.

## Optional AI (look-only)

None of this is needed. These models only find text or bubbles; they never change a pixel.

- **Text finder:** a second look for missed Japanese. Needs `rfdetr-seg-2xlarge.onnx` (not included) in Downloads and `pip install onnxruntime` (or `onnxruntime-gpu`). `--device gpu` or `--device cpu` chooses where it runs.
- **Bubble outlines:** `--ai-bubbles` sends page images to Google Gemini to tell touching bubbles apart. Set your own key in `GEMINI_API_KEY`.

## Limits

- The colour pages don't have to be cleaned first. Japanese inside white speech bubbles is wiped automatically.
- Japanese drawn over artwork (sound effects, chapter titles, captions with no bubble) mostly stays, and has to be cleaned and lettered by hand.
- Check the finished pages. Some bubbles will need fixing in the PSD.

No manga pages are included. Use pages you have the right to use.
