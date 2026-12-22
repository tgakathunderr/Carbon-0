import json, re
m = open("carbon0_main.py").read()
def section(start, end):
    a = m.index(start); b = m.index(end, a)
    return m[a:b]
s2 = section("# %% [markdown]\n# ## 2.", "# %% [markdown]\n# ## 3.")
s3 = section("# %% [markdown]\n# ## 3.", "# %% [markdown]\n# ## 4.")
s4 = section("# %% [markdown]\n# ## 4.", "# %% [markdown]\n# ## 5.")
thin = m[m.index("SCRIPT_MARKS = ("):m.index("\n\n\n", m.index("def thin_scripted"))]
s8 = section("# %% [markdown]\n# ## 8.", "# %% [markdown]\n# ## 9.")
src = (open("study_head.py").read() + "\n" + s2 + s3 + s4.replace("# ## 4. Extra school lessons (made here)", "# ## 4. School lessons (as in training; the twin reads the same ones)") +
       "# %%\n" + thin + "\n\n\n" + s8.replace("# ## 8. Talking", "# ## 4b. Talking (Carbon's talker, as released)") + open("study_tail.py").read())
open("carbon0_study.py", "w").write(src)
parts = re.split(r"^# %%", src, flags=re.M)
cells = []
for p in parts[1:]:
    if p.startswith(" [markdown]"):
        body = p[len(" [markdown]"):].strip("\n")
        if body.strip():
            cells.append({"cell_type": "markdown", "metadata": {}, "source": "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())})
    elif p.strip():
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": p.strip("\n")})
meta = json.load(open("carbon0_final.ipynb"))["metadata"]
json.dump({"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}, open("carbon0_study.ipynb", "w"), indent=1)
print(len(cells), "cells")
