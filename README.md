# stringart

Turn a photo, a video or a live webcam into string art. Every result comes with the nail order, so you can build it for real if you're patient enough. On my machine with standard settings it runs in ~5 seconds in CPU mode and ~1 second in GPU mode.

![black thread on a white board](assets/bw.jpg)

![CMYK / RGBW threads, here on a black board](assets/color.jpg)

![live mode: grey on black, colour on white, colour on black](assets/live.gif)

## Install

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Use

Run from the repo root.

```sh
python src/stringart.py photo.jpg -n 800 -x 0.1     # -> photo_strings.png + photo_strings_nails.txt
python src/stringart_color.py photo.jpg --background auto   # colour threads, white or black board
python src/stringart_live.py                         # webcam, in real time
python src/stringart_video.py clip.mp4               # every frame, with audio -> out/video/
```

`-n` is the number of nails (a multiple of 8). `-x` is how much darkness one thread adds (≈ thread width × resolution / board diameter).

`stringart.py` and `stringart_color.py` run anywhere [numba](https://numba.pydata.org) does. Live, video and `--gpu` need macOS (Metal), feel free to adapt it to Cuda :).

Tests and benchmarks are plain scripts: `python src/test_stringart.py`, `python src/benchmark.py`, etc.

## Credits

Test photos from [Unsplash](https://unsplash.com) via [Lorem Picsum](https://picsum.photos), see [images/SOURCES.txt](images/SOURCES.txt). The examples above use photos by Roksolana Zasiadko and Alexander Shustov.

MIT licence.
