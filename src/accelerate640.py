"""FP32 backend for a verified YOLO checkpoint. One instance per inference worker."""
from collections import OrderedDict
import copy
import os
import cv2
import numpy as np
import torch

os.environ.setdefault("OPENVINO_TELEMETRY_DISABLED", "1")


def convert(model):
    import openvino as ov
    model.predict(np.zeros((416,416,3), np.uint8), imgsz=640, device="cpu", verbose=False)
    net = copy.deepcopy(model.model).float().eval()
    head = net.model[-1]
    head.dynamic, head.export, head.format = True, True, "openvino"
    dim = torch.export.Dim
    shape = {0: dim("batch", min=1, max=4), 2: 32*dim("height", min=2, max=20),
             3: 32*dim("width", min=2, max=20)}
    with torch.no_grad():
        graph = torch.export.export(net, (torch.zeros(2,3,320,320),),
                                    dynamic_shapes=(shape,), strict=False)
    return ov.convert_model(graph)


class FP32:
    def __init__(self, model, graph=None, device="CPU", threads=6, batch=False):
        import openvino as ov
        self.graph = convert(model) if graph is None else graph
        self.core = ov.Core()
        self.model = model
        self.device, self.threads, self.batch = device, threads, batch
        self.options = {"INFERENCE_PRECISION_HINT":"f32", "PERFORMANCE_HINT":"LATENCY"}
        if device == "CPU":
            self.options.update(INFERENCE_NUM_THREADS=threads, NUM_STREAMS=1)
        self.buffers = OrderedDict()

    def inputs(self, shape):
        if shape not in self.buffers:
            graph = self.graph.clone()
            graph.reshape(list(shape))
            compiled = self.core.compile_model(graph, self.device, self.options)
            request = compiled.create_infer_request()
            # Keep the request alive with its writable FP32 input buffer.
            self.buffers[shape] = request, torch.empty(shape, dtype=torch.uint8)
            if len(self.buffers)>5:
                self.buffers.popitem(last=False)
        self.buffers.move_to_end(shape)
        return self.buffers[shape]

    @torch.inference_mode()
    def predict(self, image, imgsz=640, conf=.5, **kwargs):
        if imgsz != 640:
            return self.model.predict(image, imgsz=imgsz, conf=conf, **kwargs)
        frames = image if isinstance(image,list) else [image]
        # Preserve individual rectangular letterboxing, including landscape webcams.
        if len(frames)>1 and len({f.shape for f in frames})>1:
            return [self.predict(f, conf=conf, **kwargs)[0] for f in frames]
        p = self.model.predictor
        p.imgsz = [640,640]
        p.args.conf = conf
        p.batch = (['frame.jpg']*len(frames),frames,['']*len(frames))
        scaled = p.pre_transform(frames)
        h,w = scaled[0].shape[:2]
        if min(h,w)<64:
            return self.model.predict(image, imgsz=640, conf=conf, **kwargs)
        request, rgb = self.inputs((len(frames),3,h,w))
        for x,y in zip(scaled,rgb.numpy()):
            cv2.split(x, list(y[::-1]))
        buf = torch.from_numpy(request.get_input_tensor().data)
        buf.copy_(rgb).div_(255)
        request.infer()
        output = torch.from_numpy(request.get_output_tensor().data)
        return p.postprocess(output, buf, frames)

