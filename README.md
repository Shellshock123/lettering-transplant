# Lettering Transplant

Moves the English lettering from one edition of a manga onto the pages of a better one: black-and-white scans onto the colour edition, or onto a higher-quality black-and-white edition.

Both editions contain the same drawing, so the program lines the pages up, finds the speech bubbles and copies only the English lettering. No AI draws or repaints anything.

## Download

**[Download LetteringTransplant-Setup.exe](https://github.com/Shellshock123/lettering-transplant/releases/latest/download/LetteringTransplant-Setup.exe)** (Windows 10 or 11, 64-bit)

1. Open the file and click Install. Everything it needs is included, so there is nothing else to install.
2. Open **Lettering Transplant** from the desktop or the Start menu.

Windows may say "Windows protected your PC", because the installer isn't signed. Click **More info**, then **Run anyway**.

## How to use it

1. **Pages to letter:** add the folder with the colour (or better black-and-white) pages. They don't have to be cleaned.
2. **English pages:** add the folder with the English scans.
3. **Output folder:** choose where the finished pages go.
4. Click **Start**.

If the pages to letter are black-and-white, first turn on **Settings > Also letter black-and-white pages**.

To fix pages by hand, set **Settings > Save pages as** to PSD. Each PSD has the English on its own layer. When you're done editing, **Flatten PSDs to JPEG** makes the final pages.

Running again overwrites pages already in the output folder. **Settings > Don't overwrite pages already in the output folder** keeps them.

## What it does

- Matches each page to its English page by itself, including double-page spreads
- Wipes the Japanese inside the speech bubbles, then places and centres the English
- Saves JPEG, layered PSD, or both
- Saves each JPEG with the same compression settings as the original page

## Limits

- Japanese drawn over artwork (sound effects, chapter titles, captions with no bubble) mostly stays, and has to be cleaned and lettered by hand.
- Check the finished pages. Some bubbles will need fixing.

No manga pages are included. Use pages you have the right to use.

## Optional AI (look-only)

None of this is needed. These models only find text or bubbles; they never change a pixel.

- **Second look for missed Japanese:** put [`rfdetr-seg-2xlarge.onnx`](https://huggingface.co/DevilishDaoSaint/koharu-layout-rfdetr) in your Downloads folder. It isn't included because its terms are non-commercial.
- **AI bubble outlines:** sends page images to Google Gemini. Needs your own Gemini key.

## Without the installer

The program is one Python file. With Python 3.10 or newer:

```
pip install opencv-python-headless numpy pillow psd-tools
python lettering_transplant.py
```

`python lettering_transplant.py --help` lists the commands.
