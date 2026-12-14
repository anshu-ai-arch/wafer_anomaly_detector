"""A stand-in for the customer's defect definition document.

Builds one page per class as a picture, the way such documents usually look:
class name, written description, example images marked with a box and an arrow,
and one reject example (a look-alike from another class, with the reason).
Also helpers to mark or crop a defect in an example image."""
import textwrap
from PIL import Image, ImageDraw, ImageFont

RED = (220, 0, 0)


def _font(size):
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def annotate(img, box, pad=14):
    """Example image with a red box around the defect and an arrow pointing at it."""
    im = img.convert("RGB").copy()
    if not box:
        return im
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = box
    x0, y0, x1, y1 = max(x0 - pad, 2), max(y0 - pad, 2), min(x1 + pad, im.width - 3), min(y1 + pad, im.height - 3)
    d.rectangle((x0, y0, x1, y1), outline=RED, width=3)
    # arrow from the nearest free corner region towards the box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    sx = 30 if cx > im.width / 2 else im.width - 30
    sy = 30 if cy > im.height / 2 else im.height - 30
    ex = x0 if sx < x0 else x1
    ey = y0 if sy < y0 else y1
    d.line((sx, sy, ex, ey), fill=RED, width=4)
    d.ellipse((ex - 7, ey - 7, ex + 7, ey + 7), fill=RED)
    return im


def crop_to(img, box, margin=0.6, min_side=96):
    """Square crop around the defect, enlarged to the original size."""
    if not box:
        return img
    x0, y0, x1, y1 = box
    side = max(int(max(x1 - x0, y1 - y0) * (1 + 2 * margin)), min_side)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    l = min(max(cx - side // 2, 0), max(img.width - side, 0))
    t = min(max(cy - side // 2, 0), max(img.height - side, 0))
    return img.crop((l, t, min(l + side, img.width), min(t + side, img.height))).resize(img.size)


def page(cls, text, accept, reject=None, size=(1000, 760)):
    """accept: list of annotated PIL images. reject: (image, true_class, reason) or None."""
    W, H = size
    im = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(im)
    d.text((30, 20), f"Defect class: {cls}", fill="black", font=_font(34))
    y = 75
    for line in textwrap.wrap(text, 92):
        d.text((30, y), line, fill="black", font=_font(19))
        y += 26
    y += 14
    d.text((30, y), "ACCEPT - examples of this class:", fill=(0, 110, 0), font=_font(22))
    y += 34
    th = 300
    for k, ex in enumerate(accept[:2]):
        im.paste(ex.resize((th, th)), (30 + k * (th + 16), y))
    if reject:
        rx = 30 + 2 * (th + 16) + 10
        d.text((rx, y - 34), "REJECT - not this class:", fill=RED, font=_font(22))
        im.paste(reject[0].resize((th, th)), (rx, y))
        ry = y + th + 8
        for line in textwrap.wrap(f"This is {reject[1]}. {reject[2]}", 30):
            d.text((rx, ry), line, fill="black", font=_font(17))
            ry += 22
    return im
