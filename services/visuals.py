"""Validated, declarative illustrations. No model-supplied code or URLs."""
from io import BytesIO
from math import atan2, cos, pi, sin
from pathlib import Path
import textwrap
from typing import Annotated, Literal

from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Cell = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]


class Visual(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["table", "process", "drawing"]
    title: Cell
    source: str = Field(min_length=1, max_length=400)
    columns: list[Cell] = Field(min_length=2, max_length=4)
    rows: list[list[Cell]] = Field(min_length=2, max_length=8)

    @model_validator(mode="after")
    def check_shape(self):
        if any(len(row) != len(self.columns) for row in self.rows):
            raise ValueError("Разная ширина строк.")
        if self.kind == "process" and len(self.columns) != 2:
            raise ValueError("Для этапа нужны название и описание.")
        if self.kind == "drawing":
            if len(self.columns) != 3:
                raise ValueError("Нужны начальная вершина, связь и конечная вершина.")
            nodes = {row[i] for row in self.rows for i in (0, 2)}
            if len(nodes) > 8 or any(len(node) > 24 for node in nodes):
                raise ValueError("Слишком много узлов или слишком длинные подписи.")
            if any(row[0] == row[2] for row in self.rows):
                raise ValueError("Для петель используйте таблицу.")
        return self


def font(size):
    for path in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/System/Library/Fonts/Supplemental/Arial.ttf"):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    from pymupdf import Font
    return ImageFont.truetype(BytesIO(Font("cjk").buffer), size)


def render_visual(visual):
    width, size = 1000, 20
    face = font(size)
    ink, violet, pale = "#201d3d", "#5045b4", "#eeecff"
    if visual.kind == "drawing":
        nodes = list(dict.fromkeys(row[i] for row in visual.rows for i in (0, 2)))
        height = 530 + 31 * len(visual.rows)
        img = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(img)
        coords = {node: (500 + 365*cos(2*pi*i/len(nodes)), 245 + 170*sin(2*pi*i/len(nodes)))
                  for i, node in enumerate(nodes)}
        for i, (start, relation, end) in enumerate(visual.rows, 1):
            x, y = coords[start]
            u, v = coords[end]
            angle = atan2(v-y, u-x)
            a, b = (x+32*cos(angle), y+32*sin(angle)), (u-32*cos(angle), v-32*sin(angle))
            draw.line((a,b), fill=violet, width=3)
            if relation not in {"—", "-", "↔"}:
                draw.polygon([b, (b[0]-14*cos(angle-.45), b[1]-14*sin(angle-.45)),
                              (b[0]-14*cos(angle+.45), b[1]-14*sin(angle+.45))], fill=violet)
            top = 490+31*(i-1)
            prefix = f"{i}. {start}"
            draw.text((40, top), prefix, fill=ink, font=face)
            left = 50+draw.textlength(prefix, font=face)
            if relation in {"→","←","↔","—","-","->","<-","<->"}:
                right, mid = left+36, top+12
                draw.line((left,mid,right,mid), fill=violet, width=3)
                if relation in {"→","->","↔","<->"}:
                    draw.polygon([(right,mid),(right-8,mid-5),(right-8,mid+5)], fill=violet)
                if relation in {"←","<-","↔","<->"}:
                    draw.polygon([(left,mid),(left+8,mid-5),(left+8,mid+5)], fill=violet)
                draw.text((right+10,top), end, fill=ink, font=face)
            else:
                draw.text((left,top), f"{relation}   {end}", fill=ink, font=face)
        for i,(node,(x,y)) in enumerate(coords.items(),1):
            draw.ellipse((x-30,y-30,x+30,y+30),fill=pale,outline=violet,width=2)
            draw.text((x,y), node if len(node)<5 else str(i), anchor="mm", font=face, fill=ink)
            if len(node)>=5:
                draw.text((x,y+34),node,anchor="mt",font=font(15),fill=ink)
    else:
        grid = ([visual.columns] if visual.kind == "table" else []) + visual.rows
        col_width = (width-60)//len(visual.columns)
        wrapped = [[textwrap.wrap(cell,width=max(8,int(col_width/13)-2)) or [""] for cell in row] for row in grid]
        heights = [max(len(cell) for cell in row)*27+26 for row in wrapped]
        gap = 22 if visual.kind == "process" else 2
        img = Image.new("RGB",(width,30+sum(heights)+len(grid)*gap),"white")
        draw = ImageDraw.Draw(img)
        y = 12
        for i,(row,h) in enumerate(zip(wrapped,heights)):
            for j,lines in enumerate(row):
                x = 30+j*col_width
                dark = (i==0 if visual.kind=="table" else j==0)
                draw.rectangle((x,y,x+col_width-2,y+h),fill=violet if dark else pale)
                draw.multiline_text((x+10,y+10),"\n".join(lines),font=face,fill="white" if dark else ink,spacing=4)
            y += h+gap
            if visual.kind=="process" and i+1<len(grid):
                draw.line((width//2,y-gap,width//2,y-3),fill=violet,width=3)
                draw.polygon([(width//2,y-2),(width//2-6,y-10),(width//2+6,y-10)],fill=violet)
    output=BytesIO()
    img.save(output,format="PNG")
    return output.getvalue()

