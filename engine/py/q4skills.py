"""Skills for the paddock agent, in the same format as Claude's Agent Skills.

A skill is a folder with a SKILL.md: YAML front matter with name and description, then the instructions.
The folder may hold other files (scripts, references) that the instructions point to.

    ~/.paddock/skills/rapporto/SKILL.md
    ---
    name: rapporto
    description: Writes a weekly report from the git log of a repository.
    ---
    # How to write the report
    ...

Skills are used only on request: the user types /<name> in a message, and the full text of that skill goes
into the context there, as the result of a skill call. The model gets no list of skills and no tool to load one
by itself, so skills that are not used cost nothing.

Which skills exist is said by a JSON file, ~/.paddock/skills.json, made the first time by looking in
~/.paddock/skills and ~/.agents/skills (shared with other agents, as installed by `npx skills`), and made again
when one of those folders changes, so the skills installed there later are inherited too:

    {"folders": ["~/.paddock/skills", "~/.agents/skills"],
     "skills": [{"name": "grilling", "description": "...", "path": "C:/Users/.../grilling/SKILL.md"}, ...]}

Entries can be removed, renamed or added by hand; `python q4skills.py index` adds the skills found since in
"folders" and drops those whose file is gone, keeping the rest as it is. The skills of a project
(<workspace>/.paddock/skills) and folders given with --skills are read as they are, without the file; a name
found earlier hides the same name found later (project, file, --skills).
"""
import json, os, re, sys

MAX_SKILL = 24000


def _front_matter(text):
    m = re.match(r"﻿?---\s*\n(.*?)\n---\s*\n?", text, re.S)
    if not m:
        return {}, text
    meta, key = {}, None
    for line in m.group(1).splitlines():
        kv = re.match(r"^([A-Za-z_][\w-]*)\s*:\s*(.*)$", line)
        if kv:
            key, val = kv.group(1).lower(), kv.group(2).strip()
            meta[key] = "" if val in (">", "|", ">-", "|-") else val
        elif key and line.strip():
            meta[key] = (meta[key] + " " + line.strip()).strip()
    for k, v in meta.items():
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            meta[k] = v[1:-1]
    return meta, text[m.end():]


INDEX = os.path.join(os.path.expanduser("~"), ".paddock", "skills.json")
DEFAULT_FOLDERS = ["~/.paddock/skills", "~/.agents/skills"]


def dirs(workspace, extra=()):
    """Folders read directly (the project's and --skills); the others come from the index."""
    out = [os.path.join(workspace, ".paddock", "skills")] + list(extra)
    return [os.path.normpath(os.path.abspath(os.path.expanduser(d))) for d in out]


def _entry(fp, folder_name):
    try:
        with open(fp, encoding="utf-8", errors="replace") as f:
            meta, _ = _front_matter(f.read(8192))
    except OSError:
        return None
    name = re.sub(r"[^\w-]", "-", (meta.get("name") or folder_name).strip().lower())
    return {"name": name, "description": meta.get("description", "").strip()[:400],
            "path": os.path.normpath(fp)} if name else None


def scan(folder):
    folder = os.path.normpath(os.path.abspath(os.path.expanduser(folder)))
    if not os.path.isdir(folder):
        return []
    out = []
    for e in sorted(os.scandir(folder), key=lambda e: e.name.lower()):
        fp = os.path.join(e.path, "SKILL.md")
        if e.is_dir() and os.path.isfile(fp):
            x = _entry(fp, e.name)
            if x:
                out.append(x)
    return out


def _stale(path):
    """True when a folder of the index, or one of its skill folders, is newer than the index file."""
    try:
        t = os.path.getmtime(path)
        with open(path, encoding="utf-8") as f:
            folders = json.load(f).get("folders") or DEFAULT_FOLDERS
    except (OSError, ValueError):
        return True
    for d in folders:
        d = os.path.expanduser(d)
        try:
            if os.path.getmtime(d) > t or any(e.is_dir() and e.stat().st_mtime > t for e in os.scandir(d)):
                return True
        except OSError:
            continue
    return False


def read_index(path=INDEX):
    """The skills listed in the index file; the file is made on first use, and made again when one of its folders
    changed since (a skill installed in ~/.agents/skills by another agent shows up on its own)."""
    if not os.path.isfile(path) or _stale(path):
        index(path)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return []
    out = []
    for x in data.get("skills") or []:
        if isinstance(x, dict) and x.get("name") and x.get("path"):
            fp = os.path.expanduser(str(x["path"]))
            if os.path.isdir(fp):
                fp = os.path.join(fp, "SKILL.md")
            if os.path.isfile(fp):
                out.append({"name": re.sub(r"[^\w-]", "-", str(x["name"]).strip().lower()),
                            "description": str(x.get("description", ""))[:400], "path": os.path.normpath(fp)})
    return out


def index(path=INDEX):
    """Writes the index: the entries already there whose file still exists, plus the skills found since in its
    folders. Returns (kept, added)."""
    data = {}
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            data = {}
    folders = data.get("folders") or DEFAULT_FOLDERS
    old = [x for x in data.get("skills") or [] if isinstance(x, dict) and x.get("path")]
    kept = [x for x in old if os.path.exists(os.path.expanduser(str(x["path"])))]
    paths = {os.path.normcase(os.path.normpath(os.path.expanduser(str(x["path"])))) for x in kept}
    names = {x.get("name") for x in kept}
    added = []
    for d in folders:
        for x in scan(d):
            if os.path.normcase(x["path"]) not in paths and x["name"] not in names:
                added.append(x)
                names.add(x["name"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"folders": folders, "skills": kept + added}, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
    return len(kept), len(added)


def find(workspace, extra=()):
    """name -> {"name", "description", "path", "dir"}: the project's skills, then the index, then --skills."""
    d = dirs(workspace, extra)
    found = scan(d[0]) + read_index() + [x for f in d[1:] for x in scan(f)]
    skills = {}
    for x in found:
        if x["name"] not in skills:
            skills[x["name"]] = dict(x, dir=os.path.dirname(x["path"]))
    return skills


def load(skill):
    with open(skill["path"], encoding="utf-8", errors="replace") as f:
        _, body = _front_matter(f.read())
    files = []
    for dp, dns, fns in os.walk(skill["dir"]):
        dns[:] = [d for d in dns if not d.startswith(".")]
        for fn in fns:
            rel = os.path.relpath(os.path.join(dp, fn), skill["dir"])
            if rel != "SKILL.md":
                files.append(rel)
            if len(files) >= 50:
                break
    body = body.strip()
    if len(body) > MAX_SKILL:
        body = body[:MAX_SKILL] + "\n[... skill truncated]"
    out = "Skill %s (folder %s)\n\n%s" % (skill["name"], skill["dir"], body)
    if files:
        out += "\n\nOther files of the skill (read them with read, paths relative to its folder):\n" + \
               "\n".join("- " + f for f in sorted(files))
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["index"]:
        k, a = index()
        print("%s: %d skill tenute, %d aggiunte" % (INDEX, k, a))
    else:
        print(__doc__)
