#!/usr/bin/env python3
"""
Create and check the AIUQ support folder (PATHS.SUPPORT_FOLDER) on the HPC.

    python3 remote_set/support_folder.py setup <SUPPORT_FOLDER> --model neuralgcm --ics era5 --dry-run
    python3 remote_set/support_folder.py setup <SUPPORT_FOLDER> --model neuralgcm --ics era5
    python3 remote_set/support_folder.py check <SUPPORT_FOLDER> --model neuralgcm --ics era5

setup creates the folder tree and installs what the chosen models, checkpoints and IC sources need: it copies the
files found in --from, downloads those with a public source, builds the images from the recipes next to this script
and makes AIUQ-static.nc and aifs_grid.txt with their scripts in runscripts/. check only reads. Both use support_files.json, the list of the support files.

Needs Python 3.8 or newer and nothing else; apptainer or singularity to build images. Exit codes: 0 everything
needed is there, 1 something is missing or not valid, 2 wrong arguments, 130 interrupted (run it again to resume).
"""

# Built-in/Generics
import argparse
import hashlib
import http.client
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
FILE_LIST = os.path.join(HERE, "support_files.json")
CHOICES = ("models", "checkpoints", "ics", "forcings")
OK, MISSING, INVALID = "OK", "MISSING", "INVALID"
BLOCK = 1 << 20
ATTEMPTS = 5          # connections in a row without progress before giving up on a file
TIMEOUT = 60          # s without data before a connection is considered lost
RETRY_WAIT = 5        # s before the second attempt, doubled each time
NETWORK_ERRORS = (urllib.error.URLError, http.client.HTTPException, ssl.SSLError, socket.timeout, ConnectionError)


class InstallError(Exception):
    """A file could not be installed; the message says why."""


# The list ===================================================================================================

def load_list(path=FILE_LIST):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def matches(rules, chosen):
    """True if one rule has, for each of its keys, a value among the choices."""
    return any(all(set(values) & chosen[key] for key, values in rule.items()) for rule in rules)


def choose(args, listing, parser):
    """The choices as {key: set}. A model without any of its checkpoints chosen stands for all of them."""
    owner = {name: model for model, names in listing["models"].items() for name in names}
    if args.all:
        return {"models": set(listing["models"]), "checkpoints": set(owner), "ics": set(listing["ics"]),
                "forcings": set(listing["forcings"])}
    if not (args.model or args.checkpoint or args.ics or args.forcing):
        parser.error("choose what the folder is for: --model, --checkpoint, --ics, --forcing, or --all")
    checkpoints = set(args.checkpoint)
    for model in args.model:
        if not checkpoints & set(listing["models"][model]):
            checkpoints |= set(listing["models"][model])
    return {"models": {owner[name] for name in checkpoints}, "checkpoints": checkpoints, "ics": set(args.ics),
            "forcings": set(args.forcing)}


# State of a file ============================================================================================

def human(size):
    for unit in ("B", "kB", "MB", "GB"):
        if size < 1000 or unit == "GB":
            return "%.0f %s" % (size, unit) if unit == "B" else "%.1f %s" % (size, unit)
        size /= 1000.0


def checksum_of(entry):
    """(algorithm, digest) published by the source, or None."""
    return next(((name, entry[name]) for name in ("sha256", "md5") if name in entry), None)


def digest_of(path, algorithm):
    try:
        digest = hashlib.new(algorithm)
    except ValueError:                                  # md5 on systems in FIPS mode; here it only finds damage
        digest = hashlib.new(algorithm, usedforsecurity=False)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect(entry, path, checksum=False):
    """(state, explanation) of the file or folder of an entry at a path. Only reads."""
    if not os.path.exists(path):
        return (INVALID, "broken link") if os.path.islink(path) else (MISSING, "")
    kind = entry.get("kind", "file")
    if (kind == "file") != os.path.isfile(path):
        return INVALID, "it should be a %s" % ("file" if kind == "file" else "folder")
    if kind == "zarr":
        # Written by the last step of build_wave_climatology.py; the jobs refuse a store without it.
        try:
            with open(os.path.join(path, ".zattrs"), encoding="utf-8") as handle:
                complete = json.load(handle).get("complete") in (True, 1, "true")
        except (OSError, ValueError, AttributeError):
            complete = False
        return (OK, "marked complete") if complete else (INVALID, "not marked complete: unfinished build or copy")
    if kind == "netcdf-folder":
        files = [name for name in os.listdir(path) if name.endswith(".nc")]
        return (OK, "%d netCDF files, content not checked" % len(files)) if files else (MISSING, "no *.nc files in it")
    size = os.path.getsize(path)
    if "size" in entry and size != entry["size"]:
        return INVALID, "%d bytes instead of %d" % (size, entry["size"])
    if size == 0:
        return INVALID, "empty file"
    for bad in entry.get("rejected", ()):               # known wrong versions of the file
        if size == bad["size"] and digest_of(path, "sha256") == bad["sha256"]:
            return INVALID, bad["why"]
    published = checksum_of(entry)
    if checksum and published:
        if digest_of(path, published[0]) != published[1]:
            return INVALID, "wrong %s checksum" % published[0]
        return OK, "%s, %s verified" % (human(size), published[0])
    return OK, human(size) + (", size verified" if "size" in entry else ", no published size or checksum to compare")


def credential_found(credential):
    """Where a credential is configured, or None. The content is never read, so it cannot be printed."""
    names = credential["variables"]
    if all(os.environ.get(name) for name in names):
        return "environment (%s)" % ", ".join(names)
    path = os.path.expanduser(os.environ.get(credential["file_variable"]) or credential["file"])
    return path if os.path.isfile(path) else None


# Installation ===============================================================================================

def put_in_place(part, target, replace):
    """Give a finished file its final name. An existing one goes only with replace; a folder is kept as a backup."""
    if os.path.lexists(target):
        if not replace:
            raise InstallError("%s appeared in the meantime and was left as it is" % target)
        if os.path.isdir(target) and not os.path.islink(target):
            os.rename(target, "%s.before-%s.bak" % (target, time.strftime("%Y%m%dT%H%M%S")))
    os.replace(part, target)


def remove(path):
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path)
    elif os.path.lexists(path):
        os.remove(path)


def fetch(entry, part):
    """One connection: append to the partial file what is missing from it."""
    size = entry["size"]
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > size:
        os.remove(part)
        have = 0
    if have == size:
        return
    request = urllib.request.Request(entry["url"], headers={"User-Agent": "support-folder-setup"})
    if have:
        request.add_header("Range", "bytes=%d-" % have)
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        if response.status == 206:
            span = re.match(r"bytes (\d+)-\d+/(\d+)$", response.headers.get("Content-Range", ""))
            if not span or int(span.group(1)) != have:
                os.remove(part)
                raise http.client.HTTPException("the server sent another part of the file")
            total = int(span.group(2))
        else:                                           # the server does not resume: from the start
            have = 0
            total = int(response.headers.get("Content-Length") or size)
        if total != size:
            raise InstallError("the source now has %d bytes instead of %d: update support_files.json" % (total, size))
        shown = time.time()
        with open(part, "ab" if have else "wb") as handle:
            for block in iter(lambda: response.read(BLOCK), b""):
                handle.write(block)
                have += len(block)
                if time.time() - shown > 30:
                    shown = time.time()
                    print("           %s of %s" % (human(have), human(size)), flush=True)


def download(entry, target, replace):
    """Download to <target>.part, resuming it if it is there; verify; then rename."""
    part = target + ".part"
    published = checksum_of(entry)
    restarted = False
    failures = best = 0
    while True:
        resumed = os.path.exists(part)
        problem = "connection closed early"
        try:
            fetch(entry, part)
        except urllib.error.HTTPError as error:
            if error.code == 416:
                remove(part)
            elif error.code != 429 and error.code < 500:
                raise InstallError("HTTP error %d from %s" % (error.code, entry["url"]))
            problem = "HTTP error %d" % error.code
        except NETWORK_ERRORS as error:
            problem = str(getattr(error, "reason", None) or error) or type(error).__name__
        if os.path.exists(part) and os.path.getsize(part) == entry["size"]:
            if not published or digest_of(part, published[0]) == published[1]:
                break
            remove(part)
            if restarted or not resumed:
                raise InstallError("wrong %s checksum after the download: nothing was installed" % published[0])
            restarted = True                            # the old partial file may be the damaged piece
            print("           wrong checksum after resuming: starting again", flush=True)
            continue
        have = os.path.getsize(part) if os.path.exists(part) else 0
        failures = 1 if have > best else failures + 1
        best = max(best, have)
        if failures >= ATTEMPTS:
            raise InstallError("%s (%d attempts without progress); run setup again to resume" % (problem, ATTEMPTS))
        print("           %s: trying again" % problem, flush=True)
        time.sleep(RETRY_WAIT * 2 ** (failures - 1))
    put_in_place(part, target, replace)


def copy(entry, source, target, replace):
    part = target + ".part"
    remove(part)
    if os.path.isdir(source):
        shutil.copytree(source, part)
    else:
        shutil.copyfile(source, part)
    state, detail = inspect(entry, part, checksum=True)
    if state != OK:
        remove(part)
        raise InstallError("the copy of %s is not valid: %s" % (source, detail))
    put_in_place(part, target, replace)


def container_command():
    return shutil.which("apptainer") or shutil.which("singularity")


def build(recipe, target, replace):
    command = container_command()
    if not command:
        raise InstallError("neither apptainer nor singularity is in PATH (load its module?)")
    part = target + ".part"
    remove(part)
    status = subprocess.run([command, "build", part, recipe], cwd=os.path.dirname(recipe),
                            stdin=subprocess.DEVNULL).returncode
    if status or not os.path.exists(part):
        remove(part)
        raise InstallError("%s build failed (exit code %d)" % (os.path.basename(command), status))
    put_in_place(part, target, replace)


def make(entry, root, replace):
    """Run the script that makes a file, in one of its images if it needs one. The script checks its result, and
    writes it to <target>.part before giving it its name."""
    folder, name = os.path.split(os.path.join(root, entry["path"]))
    target = os.path.join(os.path.realpath(folder), name)          # a bind mount needs the real folder
    script = os.path.join(CODE, entry["script"])
    command = [sys.executable, script]
    if "images" in entry:
        image = next((name for name in entry["images"] if inspect({}, os.path.join(root, name))[0] == OK), None)
        if not image:
            raise InstallError("it needs one of the images " + ", ".join(entry["images"]))
        container = container_command()
        if not container:
            raise InstallError("neither apptainer nor singularity is in PATH (load its module?)")
        command = [container, "exec", "--bind", os.path.dirname(target), "--bind", os.path.dirname(script),
                   os.path.join(root, image), "python3", script]
    status = subprocess.run(command + ["--output", target] + (["--replace"] if replace else []),
                            stdin=subprocess.DEVNULL).returncode
    if status:
        raise InstallError("%s failed (exit code %d)" % (entry["script"], status))
    state, detail = inspect(entry, target)
    if state != OK:
        raise InstallError("%s did not write a valid file: %s" % (entry["script"], detail or "it is missing"))


# Actions ====================================================================================================

def plan(entry, root, args, available):
    """What setup does with an entry: (action, explanation, source). It only reads.

    available: paths of the entries before this one that are there or that setup is going to install."""
    target = os.path.join(root, entry["path"])
    state, detail = inspect(entry, target, args.checksum)
    if state == OK:
        return "keep", detail, None
    if state == INVALID and not args.replace:
        return "refuse", "%s; left as it is, %s" % (detail, replace_text(entry)), None
    rejected = ""
    if args.source:
        local = os.path.join(args.source, entry["path"])
        found, why = inspect(entry, local, args.checksum)
        if found == OK:
            return "copy", "from %s (%s)" % (local, why), local
        if found == INVALID:
            rejected = "%s was not used: %s. " % (local, why)
    if "url" in entry:
        part = target + ".part"
        resume = ", resuming at " + human(os.path.getsize(part)) if os.path.isfile(part) else ""
        return "download", "%s%s from %s%s" % (rejected, human(entry["size"]), entry["url"], resume), None
    if "recipe" in entry:
        recipe = os.path.join(HERE, entry["recipe"])
        if not os.path.isfile(recipe):
            return "none", rejected + no_source_text(entry, root), None
        if args.no_images:
            return "none", rejected + "image not built (--no-images)", None
        return "build", "%sfrom remote_set/%s; can take an hour or more" % (rejected, entry["recipe"]), recipe
    if "script" in entry:
        image = next((name for name in entry.get("images", ()) if name in available), None)
        if "images" in entry and not image:
            return "none", "%snot made: %s needs one of the images %s" % (
                rejected, entry["script"], ", ".join(entry["images"])), None
        return "make", "%swith %s%s; %s" % (rejected, entry["script"], " in " + image if image else "",
                                            entry["about"]), None
    return "none", rejected + no_source_text(entry, root), None


def replace_text(entry):
    return "setup --replace installs it again" if "no_source" not in entry else "setup --replace --from takes a valid copy"


def no_source_text(entry, root):
    """How to get a file that setup cannot install."""
    target = os.path.join(root, entry["path"])
    if "url" in entry:
        return "setup downloads it (%s)" % human(entry["size"])
    if "script" in entry:
        return "setup makes it with %s" % entry["script"]
    if "recipe" in entry:
        if os.path.isfile(os.path.join(HERE, entry["recipe"])):
            return "setup builds it from remote_set/%s" % entry["recipe"]
        reason = "no recipe remote_set/%s yet" % entry["recipe"]
    else:
        reason = entry["no_source"]
    text = "%s: copy it from an existing support folder to %s, or use setup --from" % (reason, target)
    if "long_job" in entry:
        text += "; or build it with 'bash %s %s %s [partition]' (%s)" % (
            entry["long_job"]["script"], target, os.path.join(root, "sif", "image_era.sif"), entry["long_job"]["about"])
    return text


def report_credentials(credentials):
    """Print where the credentials are, never what they contain. Returns the names of the required ones missing."""
    missing = []
    for item in credentials:
        where = credential_found(item)
        if where:
            print("  %-9s %s: %s (content not checked)" % ("FOUND", item["name"], where))
            continue
        print("  %-9s %s: %s. Put it in %s, see %s" % (
            MISSING if item["required"] else "OPTIONAL", item["name"], item["why"], item["file"], item["help"]))
        if item["required"]:
            missing.append(item["name"])
    return missing


def check(entries, credentials, root, checksum):
    """Print the state of every needed file; 0 if all are there and valid, 1 otherwise."""
    print("Support folder: %s" % root)
    problems = []
    for entry in entries:
        state, detail = inspect(entry, os.path.join(root, entry["path"]), checksum)
        if state != OK:
            problems.append(entry["path"])
            if state == INVALID:
                detail += "; " + replace_text(entry)
            else:
                detail = "; ".join(text for text in (detail, no_source_text(entry, root)) if text)
        print("  %-9s %s (%s)" % (state, entry["path"], detail))
    problems += report_credentials(credentials)
    if problems:
        print("\n%d missing or not valid: %s" % (len(problems), ", ".join(problems)))
        return 1
    print("\nEverything needed is there (%d files)." % len(entries))
    return 0


def free_space(root):
    while not os.path.isdir(root):
        root = os.path.dirname(root)
    return shutil.disk_usage(root).free


def setup(entries, credentials, folders, root, args):
    words = {"keep": "present", "refuse": "NOT VALID", "none": "MISSING", "copy": "copy", "download": "download",
             "build": "build", "make": "make"}
    steps, available = [], set()
    for entry in entries:                               # in the list, the images come before the files made in them
        steps.append((entry,) + plan(entry, root, args, available))
        if steps[-1][1] not in ("none", "refuse"):
            available.add(entry["path"])
    print("Support folder: %s%s" % (root, "  (dry run: nothing is changed)" if args.dry_run else ""))
    for entry, action, detail, _ in steps:
        print("  %-9s %s (%s)" % (words[action], entry["path"], detail))
    report_credentials(credentials)

    total = 0
    for entry, action, _, _ in steps:
        if action == "download":
            part = os.path.join(root, entry["path"]) + ".part"
            total += max(0, entry["size"] - (os.path.getsize(part) if os.path.isfile(part) else 0))
    free = free_space(root)
    print("To download: %s. Free on the file system: %s (your quota can be lower). Not counted: copies, images, files made by a script."
          % (human(total), human(free)))
    if total > free:
        print("WARNING: not enough space for the downloads")
    contained = [entry["path"] for entry, action, _, _ in steps
                 if action == "build" or action == "make" and "images" in entry]
    if contained and not container_command():
        print("WARNING: neither apptainer nor singularity is in PATH: setup cannot make %s" % ", ".join(contained))
    if args.dry_run:
        return 0

    for folder in folders:
        os.makedirs(os.path.join(root, folder), exist_ok=True)
    failed = {}
    # Images last: they take longest, and a failed build must not keep the files from arriving. Then what runs in them.
    def turn(step):
        return 2 if step[1] == "make" and "images" in step[0] else int(step[1] == "build")

    for entry, action, detail, source in sorted(steps, key=turn):
        if action not in ("copy", "download", "build", "make"):
            continue
        target = os.path.join(root, entry["path"])
        print("\n%s %s" % (words[action], entry["path"]), flush=True)
        try:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if action == "copy":
                copy(entry, source, target, args.replace)
            elif action == "download":
                download(entry, target, args.replace)
            elif action == "make":
                make(entry, root, args.replace)
            else:
                build(source, target, args.replace)
            print("           done", flush=True)
        except (InstallError, OSError, shutil.Error) as error:
            failed[entry["path"]] = str(error)
            print("           FAILED: %s" % error, flush=True)
    print("\nResult")
    status = check(entries, credentials, root, False)
    for path, reason in failed.items():
        print("FAILED %s: %s" % (path, reason))
    return 1 if failed else status


# Command line ===============================================================================================

def arguments(listing):
    parser = argparse.ArgumentParser(description="Create (setup) or check the AIUQ support folder.",
                                     epilog="Exit codes: 0 complete, 1 something is missing or not valid, 2 wrong arguments.")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("folder", help="the support folder (PATHS.SUPPORT_FOLDER)")
    common.add_argument("--model", action="append", default=[], choices=list(listing["models"]),
                        help="model; all its checkpoints unless --checkpoint names some. Can be repeated, as the next ones")
    common.add_argument("--checkpoint", action="append", default=[], metavar="NAME",
                        choices=[name for names in listing["models"].values() for name in names],
                        help="checkpoint (MODEL.CHECKPOINT_NAME): " + ", ".join(
                            name for names in listing["models"].values() for name in names))
    common.add_argument("--ics", action="append", default=[], choices=listing["ics"], help="source of the initial conditions")
    common.add_argument("--forcing", action="append", default=[], choices=listing["forcings"],
                        help="forcing of the AMIP runs (EXPERIMENT.FORCING_VERSION)")
    common.add_argument("--all", action="store_true", help="every model, IC source and forcing")
    common.add_argument("--checksum", action="store_true",
                        help="also compute the checksum of the files already there (slow: reads them all)")
    actions = parser.add_subparsers(dest="action", metavar="{setup,check}")
    actions.required = True
    one = actions.add_parser("setup", parents=[common], help="create the folder and install what is missing")
    one.add_argument("--dry-run", action="store_true", help="show what would be done and change nothing")
    one.add_argument("--from", dest="source", metavar="FOLDER",
                     help="copy the files found in this folder, which has the layout of a support folder")
    one.add_argument("--replace", action="store_true",
                     help="install again the existing files that are not valid (valid ones are always kept)")
    one.add_argument("--no-images", action="store_true", help="do not build container images")
    actions.add_parser("check", parents=[common], help="list what is present and what is missing; changes nothing")
    return parser


def main(argv=None):
    listing = load_list()
    parser = arguments(listing)
    args = parser.parse_args(argv)
    chosen = choose(args, listing, parser)
    root = os.path.abspath(os.path.expanduser(args.folder))
    if os.path.exists(root) and not os.path.isdir(root):
        parser.error("%s is not a folder" % root)
    entries = [entry for entry in listing["files"] if matches(entry["needed_by"], chosen)]
    credentials = [item for item in listing["credentials"] if matches(item["needed_by"], chosen)]
    if not chosen["ics"]:
        print("Note: no --ics given, the files of the initial conditions are not considered")
    if not chosen["checkpoints"]:
        print("Note: no --model or --checkpoint given, the files of the models are not considered")
    if args.action == "check":
        return check(entries, credentials, root, args.checksum)
    if args.source:
        args.source = os.path.abspath(os.path.expanduser(args.source))
        if not os.path.isdir(args.source):
            parser.error("--from: %s is not a folder" % args.source)
        if os.path.realpath(args.source) == os.path.realpath(root):
            parser.error("--from is the support folder itself")
    return setup(entries, credentials, listing["folders"], root, args)


if __name__ == "__main__":
    if sys.version_info < (3, 8):
        sys.exit("support_folder.py needs Python 3.8 or newer (load a Python module)")
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Run the same command again to resume.", file=sys.stderr)
        sys.exit(130)
