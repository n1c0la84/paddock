"""Background commands of the agent: shell commands that keep running while the model goes on (a server, a long
scan, a build). Each job writes stdout and stderr to a log file; the model reads it with job_output, stops it with
job_stop, and is told when it ends (q4agent attaches the news to the next tool result, or starts a turn of its own
when the chat is idle). Jobs live as long as the server: its process tree goes with it."""
import os
import subprocess
import threading
import time

MAX_PER_SESSION = 4          # running jobs of one chat
READ_MAX = 12000             # characters of output returned by one read (the newest ones)
NOTE_TAIL = 1500             # characters of output in the note sent when a job ends

CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_PROCESS_GROUP = 0x00000200


def _dur(s):
    s = int(s)
    return "%dh%02dm" % (s // 3600, s % 3600 // 60) if s >= 3600 else "%dm%02ds" % (s // 60, s % 60) if s >= 60 \
        else "%ds" % s


class Job:
    def __init__(self, jid, sid, command, cwd, log):
        self.id, self.sid, self.command, self.cwd, self.log = jid, sid, command, cwd, log
        self.proc = None
        self.started = time.time()
        self.ended = None
        self.code = None
        self.stopped = False       # ended by job_stop or by the user
        self.read_pos = 0          # bytes of the log the model has already been given

    def running(self):
        return self.ended is None

    def status(self):
        if self.running():
            return "running for %s" % _dur(time.time() - self.started)
        how = "stopped" if self.stopped else "exit code %s" % self.code
        return "finished (%s) after %s" % (how, _dur(self.ended - self.started))

    def info(self):
        return {"id": self.id, "command": self.command, "running": self.running(), "status": self.status(),
                "code": self.code, "stopped": self.stopped, "started": self.started, "ended": self.ended}


class Jobs:
    def __init__(self, log_dir, on_end=None):
        self.dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.jobs = {}             # id -> Job
        self.n = 0
        self.lock = threading.Lock()
        self.on_end = on_end       # on_end(job), from the watcher thread

    def of(self, sid):
        return [j for j in self.jobs.values() if j.sid == sid]

    def start(self, sid, command, cwd):
        with self.lock:
            if sum(1 for j in self.of(sid) if j.running()) >= MAX_PER_SESSION:
                raise ValueError("%d background commands are already running in this chat: stop one with job_stop "
                                 "first" % MAX_PER_SESSION)
            self.n += 1
            jid = "j%d" % self.n
            job = Job(jid, sid, command, cwd, os.path.join(self.dir, "%s-%s.log" % (sid, jid)))
            self.jobs[jid] = job
        out = open(job.log, "wb")
        try:
            job.proc = subprocess.Popen(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                 "[Console]::OutputEncoding=[Text.Encoding]::UTF8; " + command],
                cwd=cwd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                creationflags=CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        except OSError:
            out.close()
            with self.lock:
                del self.jobs[jid]
            raise
        out.close()                # the child has its own handle
        threading.Thread(target=self._watch, args=(job,), daemon=True).start()
        return job

    def _watch(self, job):
        code = job.proc.wait()
        job.code, job.ended = code, time.time()
        if self.on_end:
            try:
                self.on_end(job)
            except Exception:  # noqa: BLE001
                pass

    def get(self, jid, sid=None):
        j = self.jobs.get(str(jid or "").strip())
        return j if j and (sid is None or j.sid == sid) else None

    def _tail(self, job, start, limit):
        try:
            size = os.path.getsize(job.log)
            with open(job.log, "rb") as f:
                f.seek(max(start, size - limit * 2))
                data = f.read()
        except OSError:
            return "", 0
        text = data.decode("utf-8", "replace").replace("\r\n", "\n")
        cut = max(0, size - limit * 2) > start or len(text) > limit
        return (("[... earlier output not shown ...]\n" + text[-limit:]) if cut else text), size

    def read(self, job, everything=False):
        """New output since the last read (or the newest READ_MAX characters with everything), plus the status."""
        text, size = self._tail(job, 0 if everything else job.read_pos, READ_MAX)
        job.read_pos = size
        head = "job %s (%s): %s" % (job.id, job.command if len(job.command) < 200 else job.command[:197] + "...",
                                    job.status())
        return head + "\n" + (text.strip() or "(no new output)")

    def end_note(self, job):
        text, _ = self._tail(job, 0, NOTE_TAIL)
        return ("[paddock harness] Background command %s has %s: %s\nLast output:\n%s"
                % (job.id, job.status(), job.command if len(job.command) < 300 else job.command[:297] + "...",
                   text.strip() or "(no output)"))

    def stop(self, job):
        if not job.running():
            return False
        job.stopped = True
        if os.name == "nt":            # the whole tree: powershell and what it started
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(job.proc.pid)], capture_output=True)
        else:
            job.proc.kill()
        try:
            job.proc.wait(10)
        except subprocess.TimeoutExpired:
            pass
        return True

    def listing(self, sid):
        js = self.of(sid)
        if not js:
            return "no background commands in this chat"
        return "\n".join("%s: %s - %s" % (j.id, j.status(), j.command if len(j.command) < 160 else
                                           j.command[:157] + "...") for j in js)
