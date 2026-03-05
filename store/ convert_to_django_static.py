from pathlib import Path
import re

BASE = Path(__file__).resolve().parent.parent  # يرجع لجذر المشروع (جنب manage.py)
src = BASE / "index.html"
dst = BASE / "home.html"

html = src.read_text(encoding="utf-8")

if "{% load static %}" not in html:
    html = "{% load static %}\n" + html

html = re.sub(r'href="(css/[^"]+)"', r'href="{% static \'\1\' %}"', html)
html = re.sub(r'src="(js/[^"]+)"', r'src="{% static \'\1\' %}"', html)
html = re.sub(r'src="(img/[^"]+)"', r'src="{% static \'\1\' %}"', html)
html = re.sub(r'data-setbg="(img/[^"]+)"', r'data-setbg="{% static \'\1\' %}"', html)

dst.write_text(html, encoding="utf-8")
print("✅ Done -> home.html")