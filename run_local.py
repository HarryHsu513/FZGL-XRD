# -*- coding: utf-8 -*-
"""
在自己電腦上執行 XRD Studio（自己使用時建議用這個方式）。
執行：python run_local.py   → 自動開啟 http://127.0.0.1:8000/
結束：在這個視窗按 Ctrl+C（Spyder 可按 Console 的停止鍵）。

和放在 GitHub Pages 上的差別：「鑑定」分頁可以直接在工具內顯示 webmineral 的查詢結果。
webmineral 不允許其他網頁從瀏覽器直接讀取它的結果，所以由這支程式在本機代為查詢
（只轉送 webmineral X-Ray 搜尋頁，一次查詢等同你自己在網頁上按一次 Submit）。
需要網路（第一次會從 jsDelivr 下載瀏覽器用的 Python 執行環境，之後由瀏覽器快取）。
"""
import functools
import http.server
import json
import os
import re
import socket
import subprocess
import sys
import threading
import urllib.parse
import urllib.request
import webbrowser

PORT = 8000
HERE = os.path.dirname(os.path.abspath(__file__))
WM_URL = "https://webmineral.com/MySQL/xray.php"
NUM = re.compile(r"^\d{0,3}(\.\d{1,6})?$")


class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path != "/wm":
            return super().do_GET()
        q = urllib.parse.parse_qs(u.query)
        if "ping" in q:
            return self._send(200, json.dumps({"ok": True, "dir": HERE}).encode(), "application/json")
        params = {"lambda": "1.54056 - CuKa1", "chem": "", "submit": "Submit"}
        for k in ("ed1", "ed2", "ed3", "minmax", "st"):
            v = (q.get(k) or [""])[0].strip()
            if v and not NUM.match(v):
                return self._send(400, b"bad parameter", "text/plain")
            params[k] = v
        req = urllib.request.Request(WM_URL + "?" + urllib.parse.urlencode(params),
                                     headers={"User-Agent": "Mozilla/5.0 (XRD Studio personal use)"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                body = r.read()
        except Exception as e:
            return self._send(502, ("webmineral 無法連線：%s" % e).encode("utf-8"), "text/plain; charset=utf-8")
        self._send(200, body, "text/html; charset=windows-1252")

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def say(msg):
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(msg.encode("ascii", "replace").decode("ascii"), flush=True)


def check_files():
    """啟動前檢查必要檔案；缺少礦物資料庫時自動從 RRUFF 下載並建立。"""
    missing = [f for f in ("index.html", "worker.js", "xrd_core.py") if not os.path.exists(os.path.join(HERE, f))]
    if missing:
        say("[!] 缺少檔案 / missing files: " + ", ".join(missing) + "  (請和 run_local.py 放在同一個資料夾)")
    if not (os.path.exists(os.path.join(HERE, "fonts.zip")) or os.path.isdir(os.path.join(HERE, "fonts"))):
        say("[!] 找不到 fonts.zip：圖中文字會改用替代字型 / fonts.zip not found")
    has_db = any(os.path.exists(os.path.join(HERE, *p)) for p in (("minerals.json.gz",), ("data", "minerals.json.gz")))
    builder = os.path.join(HERE, "tools", "build_mineral_db.py")
    if not has_db:
        if os.path.exists(builder):
            say("[i] 找不到 minerals.json.gz，正在從 RRUFF 下載並建立（約 60 MB，需要幾分鐘）…")
            try:
                subprocess.run([sys.executable, builder], check=True)
            except Exception as e:  # noqa: BLE001
                say("[!] 建立失敗 / build failed: %s  →「鑑定」功能暫時無法使用" % e)
        else:
            say("[!] 找不到 minerals.json.gz，「鑑定」功能無法使用 / mineral database not found")


def port_busy(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def ping(port):
    """這個 port 上是不是已經在執行（同一個資料夾的）XRD Studio。"""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # 本機連線不經過代理伺服器
    try:
        with opener.open("http://127.0.0.1:%d/wm?ping=1" % port, timeout=2) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None


def start():
    """
    優先使用 8000（「我的樣式」存在瀏覽器裡，是依網址分開保存的，固定網址才找得到）。
    8000 已經在執行這個資料夾的 XRD Studio（例如重複執行）→ 直接開啟瀏覽器；被其他程式佔用 → 改用 8001–8010。
    """
    for port in range(PORT, PORT + 11):
        url = "http://127.0.0.1:%d/" % port
        if port_busy(port):
            info = ping(port)
            if info and info.get("ok") and os.path.normcase(str(info.get("dir", ""))) == os.path.normcase(HERE):
                say("XRD Studio 已經在執行：" + url + "（直接開啟瀏覽器）")
                webbrowser.open(url)
                return
            continue
        try:
            server = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=HERE))
        except OSError:
            continue
        if port != PORT:
            say("[i] %d 已被其他程式（或另一個資料夾的 XRD Studio）使用，改用 %d。" % (PORT, port))
            say("    「我的樣式」依網址分開保存；關掉佔用 %d 的程式後重新執行，就會回到原本的網址。" % PORT)
        say("XRD Studio: " + url + "  (Ctrl+C to stop)")
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return
    say("[!] %d–%d 都被佔用，無法啟動。請關掉其他程式後再試。" % (PORT, PORT + 10))


Handler.extensions_map.update({".js": "text/javascript", ".py": "text/plain; charset=utf-8", ".gz": "application/gzip"})
check_files()
start()
