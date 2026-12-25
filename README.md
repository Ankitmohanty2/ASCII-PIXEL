# ASCII Pixel

Python scripts for rendering images and videos as ASCII art with OpenCV and Pygame.

## Features

- **Image-to-ASCII:** Render coloured or black-and-white images with cropping, background selection, shake animation, and PNG/JPEG/GIF output.
- **Video-to-ASCII:** Play videos as smooth black-and-white ASCII art.
- **Coloured video:** Play a sample video with the original frame colours.

## Requirements

- Python 3
- OpenCV
- NumPy
- Pygame
- Pillow (required for animated GIF output)

Install the Python packages:


```bash
pip install opencv-python numpy pygame pillow
```

## Usage

### Render an image

```bash
python ascii_image.py path/to/image.jpg
```

If no image is provided, the script uses the first PNG/JPEG/BMP/WEBP file in the project directory.

Useful options:

```bash
python ascii_image.py path/to/image.jpg --columns 260 --bg black
python ascii_image.py path/to/image.jpg --bw --save output.png
python ascii_image.py path/to/image.jpg --save output.gif --shake
python ascii_image.py path/to/image.jpg --no-display --save output.png
```

Run `python ascii_image.py --help` for all options.

### Play a video as ASCII

```bash
python eye.py eye.mp4
```

The video player loops automatically and supports these controls:

- **Space:** Pause or resume
- **R:** Restart
- **Esc** or **Q:** Quit

You can change the width, background, or cropping:

```bash
python eye.py eye.mp4 --columns 260 --bg black
python eye.py eye.mp4 --bg white --no-crop
```

### Play the coloured video sample

```bash
python colour_eye.py
```

This script plays `eye.mp4` in a coloured ASCII character grid. Press **Esc** to quit.
