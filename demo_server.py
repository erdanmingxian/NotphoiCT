"""A local-only demo, no external service or API key required."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse
import hashlib
import json
import re
import socket
import tempfile
import threading
import webbrowser
import uuid
from urllib.parse import urlparse
from config import ROOT, RESULTS_DIR
from predict import load_bundle, predict_image
from candidates import propose_candidates, METHOD

MAX_BYTES=12*1024*1024
API_VERSION=6
UI_BUILD='input-preview-bound-results-v1'

class LocalDemoServer(ThreadingHTTPServer):
    # Windows SO_REUSEADDR may bind a second listener to the same port.
    # An exclusive socket makes the port fallback deterministic and safe.
    allow_reuse_address=False

    def server_bind(self):
        if hasattr(socket,'SO_EXCLUSIVEADDRUSE'):
            self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        return super().server_bind()

def make_handler(bundle):
    class Handler(BaseHTTPRequestHandler):
        def send(self,status,body,content_type='application/json; charset=utf-8'):
            data=json.dumps(body,ensure_ascii=False,allow_nan=False).encode('utf-8') if isinstance(body,(dict,list)) else body
            self.send_response(status)
            self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            route=urlparse(self.path)
            if route.path=='/':
                return self.send(200,(ROOT/'demo.html').read_bytes(),'text/html; charset=utf-8')
            if route.path=='/api/status':
                metadata=json.loads((RESULTS_DIR/'run_metadata.json').read_text(encoding='utf-8'))
                return self.send(200,{'workflow_version':API_VERSION,'ui_build':UI_BUILD,'architecture':'binary_cascade','display':'three_class_combined_scores','run_id':bundle.get('run_id'),'model':bundle['selected_model'],'stage1_model':bundle['stage1']['selected_model'],'stage2_model':bundle['stage2']['selected_model'],'metrics':bundle['test_metrics'],'unique_images':metadata['unique_images'],'train':metadata['train_images'],'test':metadata['test_images'],'evaluation_mode':metadata['evaluation_mode'],'localization':{'method':METHOD,'trained_detector':False,'validated':False}})
            if route.path.startswith('/figures/'):
                name=route.path.removeprefix('/figures/')
                path=RESULTS_DIR/'figures'/name
                if '/' in name or '\\' in name or not name.endswith('.png') or not path.is_file():
                    return self.send(404,{'error':'Not found'})
                return self.send(200,path.read_bytes(),'image/png')
            if route.path=='/favicon.ico':
                return self.send(204,b'','image/x-icon')
            return self.send(404,{'error':'Not found'})

        def do_POST(self):
            if self.path not in {'/api/predict','/api/localize'}:
                return self.send(404,{'error':'Not found'})
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=MAX_BYTES:
                    return self.send(413,{'error':'Chọn một ảnh JPG/PNG, dung lượng tối đa 12 MB.'})
                image_bytes=self.rfile.read(size)
                if len(image_bytes)!=size:
                    return self.send(400,{'error':'Ảnh tải lên chưa đầy đủ. Hãy chọn lại ảnh.'})
                image_sha256=hashlib.sha256(image_bytes).hexdigest()
                request_id=self.headers.get('X-Request-ID') or uuid.uuid4().hex
                if not re.fullmatch(r'[A-Za-z0-9_-]{1,96}',request_id):
                    return self.send(400,{'error':'Mã lượt phân tích không hợp lệ.'})
                with tempfile.TemporaryDirectory(prefix='notphoi_') as temp:
                    path=Path(temp)/'uploaded_image'
                    path.write_bytes(image_bytes)
                    if self.path=='/api/predict':
                        result=predict_image(path,bundle)
                        result['prediction_type']='hierarchical_image_classification'
                        result['image']='Ảnh được chọn'
                    else:
                        result=propose_candidates(path)
                result.update({'workflow_version':API_VERSION,'ui_build':UI_BUILD,
                    'image_sha256':image_sha256,'request_id':request_id,'model_run_id':bundle.get('run_id')})
                return self.send(200,result)
            except Exception as exc:
                return self.send(400,{'error':f'Không đọc được ảnh: {exc}'})
    return Handler

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8771)
    parser.add_argument('--no-browser',action='store_true')
    args=parser.parse_args()
    bundle=load_bundle()
    try:
        server=LocalDemoServer(('127.0.0.1',args.port),make_handler(bundle))
    except OSError as exc:
        if exc.errno not in {13,48,98,10013,10048}:
            raise
        server=LocalDemoServer(('127.0.0.1',0),make_handler(bundle))
        print(f'Port {args.port} is unavailable; using an available local port.',flush=True)
    url=f'http://127.0.0.1:{server.server_address[1]}'
    print(f'Demo: {url}\nModel: {bundle["selected_model"]}\nPress Ctrl+C to stop.',flush=True)
    if not args.no_browser:
        threading.Timer(1,lambda:webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__=='__main__':
    main()
