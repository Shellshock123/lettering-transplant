# Lettering Transplant

Moves the English lettering from one edition of a manga onto the pages of a better one: black-and-white scans onto the colour edition, or onto a higher-quality black-and-white edition.

Both editions contain the same drawing, so the program lines the pages up, finds the speech bubbles and copies only the English lettering. No AI draws or repaints anything.

## Download

Everything it needs is included, so there is nothing else to install.

| System | Download |
|---|---|
| Windows 10 or 11 | [Installer](https://github.com/Shellshock123/lettering-transplant/releases/latest/download/LetteringTransplant-Setup.exe) or [portable zip](https://github.com/Shellshock123/lettering-transplant/releases/latest/download/LetteringTransplant-Portable.zip) |
| Windows on ARM | [Installer](https://github.com/Shellshock123/lettering-transplant/releases/latest/download/LetteringTransplant-Setup-Windows-ARM64.exe) or [portable zip](https://github.com/Shellshock123/lettering-transplant/releases/latest/download/LetteringTransplant-Portable-Windows-ARM64.zip) |
| Mac with Apple silicon (M1 or newer), macOS 14+ | [Zip](https://github.com/Shellshock123/lettering-transplant/releases/latest/download/LetteringTransplant-Mac-AppleSilicon.zip) |
| Mac with Intel, macOS 13+ | [Zip](https://github.com/Shellshock123/lettering-transplant/releases/latest/download/LetteringTransplant-Mac-Intel.zip) |
| Linux, 64-bit Intel/AMD | [tar.gz](https://github.com/Shellshock123/lettering-transplant/releases/latest/download/LetteringTransplant-Linux-x64.tar.gz) |
| Linux, 64-bit ARM | [tar.gz](https://github.com/Shellshock123/lettering-transplant/releases/latest/download/LetteringTransplant-Linux-ARM64.tar.gz) |

The Mac and Windows on ARM versions are new and haven't been tried on a real machine yet. If one doesn't open, please [open an issue](https://github.com/Shellshock123/lettering-transplant/issues).

**Windows:** run the installer, then open **Lettering Transplant** from the desktop or the Start menu. For the portable version, extract the whole zip anywhere and open **Lettering Transplant.exe**; settings stay in that folder. Windows may say "Windows protected your PC", because the files aren't signed. Click **More info**, then **Run anyway**.

**Mac:** open the zip, move **Lettering Transplant** to Applications and open it. macOS blocks it the first time, because the app isn't signed with an Apple certificate. Go to **System Settings > Privacy & Security**, scroll down and click **Open Anyway**.

**Linux:** extract the archive and run `./lettering-transplant` in the extracted folder. `./add-to-menu.sh` adds it to your applications menu.

## How to use it

1. **Pages to letter:** add the folder with the colour (or better black-and-white) pages. They don't have to be cleaned.
2. **English pages:** add the folder with the English scans.
3. **Output folder:** choose where the finished pages go.
4. Click **Start**. The pages are prepared as drafts; nothing is saved yet.
5. In the **Review** tab, go through the pages in order, fix what needs fixing, and press **Save page and go on**. Only then is a page written to the output folder.

To save everything straight away without looking, untick **Review pages before saving**.

### Review tools

**Red box:** drag a box around a mistake on either page, then press a button (or its number key):

| Key | What it does |
|---|---|
| 1 | Clean Japanese text |
| 2 | Undo white patch: brings the drawing back, except right under the Japanese characters |
| 3 | Fill patch with the colour around it (for plain backgrounds) |
| 4 | Return Japanese text, and remove the English there |
| 5 | Centre text in its speech bubble |
| 6 | Copy the English here |
| 7 | White edge around the text |

For a caption the program skipped, press 1, 3 and 6.

**Layers:** switch the English text, the cleaned parts and the colour page on and off. **Show missing English in red** marks letters that are in the English scan but not on your page. Sound effects light up too, because they stay Japanese on purpose.

Other tools:

- **Move text:** click English text and drag it, drag a corner to resize it, or press Delete to remove it
- **Copy from English:** drag a box around lettering that was missed, and it lands in the same place
- **Erase:** paint over leftover Japanese; it is filled with the flat colour around it
- **Restore original:** paint over a spot to bring the original page back there

Ctrl + mouse wheel zooms, the right mouse button moves the page around, and Ctrl+Z undoes. Changes are kept as you work, so you can close the program and carry on later.

A black-and-white edition is recognised by itself. If the pages to letter are a mix, and the black-and-white ones need lettering too, turn on **Settings > Also letter black-and-white pages**.

To fix pages by hand, set **Settings > Save pages as** to PSD. Each PSD has the English on its own layer. When you're done editing, **Flatten PSDs to JPEG** makes the final pages.

Running again overwrites pages already in the output folder. **Settings > Don't overwrite pages already in the output folder** keeps them.

## What it does

- Matches each page to its English page by itself, including double-page spreads
- Wipes the Japanese inside the speech bubbles, then places and centres the English
- Letters captions on the drawing too: the Japanese is cleaned and the English gets a white edge
- Copies the cover page as it is (**Settings > Skip the cover page**)
- Saves JPEG, layered PSD, or both
- Saves each JPEG with the same compression settings as the original page

## Limits

- Sound effects outside speech bubbles stay Japanese on purpose. Coloured chapter titles and handwriting mostly stay too.
- Where a caption stood on a drawing with several colours, some white can stay visible.
- Some bubbles will need fixing by hand. That's what the Review tab is for.

No manga pages are included. Use pages you have the right to use.

## Optional AI (look-only)

None of this is needed. These models only find text or bubbles; they never change a pixel.

- **Text finder (recommended):** finds text the program would miss on its own, and gives clearly better pages. Put [`rfdetr-seg-2xlarge.onnx`](https://huggingface.co/DevilishDaoSaint/koharu-layout-rfdetr) in your Downloads folder. It runs on your computer. It isn't included because its terms are non-commercial.
- **AI bubble outlines:** sends page images to Google Gemini to help centre the text. Needs your own Gemini key.

## Without the installer

The program is one Python file. With Python 3.10 or newer:

```
pip install opencv-python-headless numpy pillow psd-tools
python lettering_transplant.py
```

`python lettering_transplant.py --help` lists the commands.
