import os,sys,socket,webbrowser,threading,time
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
root=Path(__file__).resolve().parent
os.chdir(root)
os.environ.update(HF_HUB_OFFLINE="1",CIVIC_DB=str(root/"data/processed/civic.db"))
(root/"data/processed").mkdir(exist_ok=True,parents=True)
from backend.app.api.main import app as api
from fastapi import FastAPI
from starlette.staticfiles import StaticFiles
import uvicorn
app=FastAPI(docs_url=None,openapi_url=None)
app.mount("/api",api)
class Site(StaticFiles):
    async def get_response(self,path,scope):
        from starlette.exceptions import HTTPException
        try:return await super().get_response(path,scope)
        except HTTPException as e:
            if e.status_code==404 and "text/html" in dict(scope["headers"]).get(b"accept",b"").decode():return await super().get_response("index.html",scope)
            raise
app.mount("/",Site(directory="frontend/dist",html=True))
if __name__=="__main__":
    from backend.app.services.runs import bootstrap
    bootstrap()
    if "--test" in sys.argv:
        from fastapi.testclient import TestClient
        c=TestClient(app)
        for path in ["/","/api/health","/api/state"]:
            r=c.get(path);print(path,r.status_code,len(r.content));r.raise_for_status()
        print(c.get("/api/health").json())
        sys.exit()
    s=socket.socket()
    s.bind(("127.0.0.1",0))
    url="http://127.0.0.1:"+str(s.getsockname()[1])
    server=uvicorn.Server(uvicorn.Config(app,lifespan="off"))
    def launch():
        while not server.started:time.sleep(.15)
        print("Dashboard",url,"  Press Ctrl+C to stop.")
        webbrowser.open(url)
    threading.Thread(target=launch,daemon=True).start()
    server.run(sockets=[s])

