from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import threading
from playwright.sync_api import sync_playwright
class Handler(SimpleHTTPRequestHandler):
    def log_message(self,*a): pass
server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
threading.Thread(target=server.serve_forever,daemon=True).start()
url=f"http://127.0.0.1:{server.server_port}/index.html"
out=Path("earth-screenshots");out.mkdir(exist_ok=True)
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True,args=["--no-sandbox"])
    for width,height in [(1440,900),(390,844),(320,568)]:
        ctx=browser.new_context(viewport={"width":width,"height":height},device_scale_factor=1,is_mobile=width<768,has_touch=width<768)
        def route(r):
            u=r.request.url
            if 'cdnjs.cloudflare.com/ajax/libs/tone/14.7.77/Tone.js' in u:r.fulfill(path='/tmp/Tone.js',content_type='application/javascript')
            elif 'fonts.googleapis.com/' in u or 'fonts.gstatic.com/' in u or 'open-meteo.com/' in u:r.abort()
            else:r.continue_()
        ctx.route("**/*",route)
        page=ctx.new_page()
        errors=[]
        page.on("pageerror",lambda e: errors.append(str(e)))
        page.goto(url,wait_until="domcontentloaded")
        page.locator(".city-chip").first.wait_for()
        assert page.locator(".city-chip").count()>=10
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert page.locator("#btnPlay").is_visible()
        if width in (1440,390):page.screenshot(path=str(out/f"home-{width}.png"))
        page.locator("#volumeSlider").fill("0")
        assert page.evaluate("app.engine.volume===0")
        page.reload(wait_until="domcontentloaded")
        page.locator(".city-chip").first.wait_for()
        assert page.locator("#volumeSlider").input_value()=="0"
        assert page.evaluate("app.engine.volume===0")
        page.locator('.city-chip[data-city="tokyo"]').click()
        assert page.locator('.city-chip[data-city="tokyo"]').get_attribute("aria-pressed")=="true"
        page.locator("#btnSettings").click()
        assert page.locator(".modal").is_visible()
        if width==390:page.screenshot(path=str(out/"settings-390.png"))
        page.locator("#checkDemo").check()
        page.locator("#modalSave").click()
        assert not page.locator(".modal").is_visible()
        page.locator("#btnPlay").click()
        page.wait_for_function("document.getElementById('btnPlay').getAttribute('aria-pressed')==='true'",timeout=20000)
        page.wait_for_function("document.getElementById('statusLabel').textContent==='模拟数据'",timeout=15000)
        assert page.locator("#centerCity").inner_text()=="东京"
        assert page.evaluate("app.engine.masterGain.gain.value===0")
        page.locator("#volumeSlider").fill("28")
        page.wait_for_function("Math.abs(app.engine.masterGain.gain.value-0.28)<0.02",timeout=5000)
        assert page.locator("#volumeSlider").get_attribute("aria-valuetext")=="28%"
        assert page.locator("#temp_london").inner_text()=="--"
        if width<1001:
            page.locator("#btnMapping").click()
            assert page.locator("#mappingPanel").is_visible()
            assert page.locator("#btnMapping").get_attribute("aria-expanded")=="true"
            if width==390:page.screenshot(path=str(out/"mapping-390.png"))
            page.locator("#btnMapping").click()
            assert not page.locator("#mappingPanel").is_visible()
        else:
            assert page.locator("#mappingPanel").is_visible()
        page.locator("#btnPlay").click()
        assert page.locator("#btnPlay").get_attribute("aria-pressed")=="false"
        assert page.locator("#statusLabel").inner_text()=="已暂停"
        assert not errors, (width, errors)
        print(f"PASS {width}x{height}: city selection, scroll, settings, demo playback/pause, truthful data label, mapping toggle",flush=True)
        ctx.close()
    browser.close()
