"""Preview/import the backlog with GitHub CLI. Dry-run unless --apply."""
import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def gh(*args):
    return subprocess.run(["gh",*args],text=True,capture_output=True,check=True).stdout

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",required=True)
    p.add_argument("--apply",action="store_true")
    args=p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",args.repo):
        p.error("repo must be OWNER/NAME")
    issues=json.loads((ROOT/"planning/issues.json").read_text())
    members={m["role"]:m["github"] for m in json.loads((ROOT/"config/team.json").read_text())["members"]}
    existing=[]
    if args.apply:
        existing=json.loads(gh("issue","list","--repo",args.repo,"--state","all","--limit","1000","--json","title"))
    titles={item["title"] for item in existing}
    for issue in issues:
        title=f'[{issue["id"]}] {issue["title"]}'
        if title in titles:
            print(f"SKIP {title}");continue
        if not args.apply:
            print(f'PREVIEW {title} | owner={issue["owner"]} | depends={issue["depends"]}');continue
        with tempfile.TemporaryDirectory() as folder:
            bodyfile=Path(folder)/"body.md";bodyfile.write_text(issue["body"])
            command=["issue","create","--repo",args.repo,"--title",title,"--body-file",str(bodyfile)]
            username=members[issue["owner"]].strip().lstrip("@")
            if username:
                command += ["--assignee",username]
            print(gh(*command).strip());titles.add(title)

if __name__=="__main__":
    main()
