"""Turn the trained weights (two of TotalSegmentator's models, Apache-2.0) into the files ribprint ships.

    python packaging/export_anatomy.py ribs  MODEL_FOLDER ribprint/anatomy.onnx
    python packaging/export_anatomy.py spine MODEL_FOLDER ribprint/anatomy_spine.onnx

Only for whoever builds ribprint: it needs PyTorch and nnU-Net. The app needs neither, and never downloads anything.
MODEL_FOLDER is the nnUNetTrainer... folder of dataset 295 (ribs) or 292 (vertebrae). The 24 ribs come out as one
part, and so do the vertebrae with the sacrum, which keeps the memory for a whole scan small: the first file answers
with background, rib, breastbone, cartilage, the second with background, spine."""
import sys

import torch


class Parts(torch.nn.Module):
    def __init__(self, net, which):
        super().__init__()
        self.net, self.which = net, which

    def forward(self, x):
        y = self.net(x)
        if self.which == "spine":
            return torch.cat([y[:, :1], y[:, 1:].amax(1, keepdim=True)], 1)
        return torch.cat([y[:, :1], y[:, 1:25].amax(1, keepdim=True), y[:, 25:27]], 1)


def halve(path):
    """Keep the weights in half precision (62 MB, not 125: GitHub takes no file over 100). They are turned back when the
    file is opened, so the sums are still done in single precision."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper
    m = onnx.load(path)
    keep, casts = [], []
    for w in m.graph.initializer:
        a = numpy_helper.to_array(w)
        if a.dtype == np.float32 and a.size > 1000:
            assert np.abs(a).max() < 6e4
            keep.append(numpy_helper.from_array(a.astype(np.float16), w.name + "_half"))
            casts.append(helper.make_node("Cast", [w.name + "_half"], [w.name], to=onnx.TensorProto.FLOAT))
        else:
            keep.append(w)
    nodes = casts + list(m.graph.node)
    del m.graph.initializer[:], m.graph.node[:]
    m.graph.initializer.extend(keep)
    m.graph.node.extend(nodes)
    onnx.checker.check_model(m)
    onnx.save(m, path)


def main(which, folder, out):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    p = nnUNetPredictor(device=torch.device("cpu"), use_mirroring=False)
    p.initialize_from_trained_model_folder(folder, use_folds=(0,), checkpoint_name="checkpoint_final.pth")
    names = p.dataset_json["labels"]
    if which == "ribs":
        assert names["sternum"] == 25 and names["costal_cartilages"] == 26 and names["rib_right_12"] == 24, names
    else:
        assert all(n == "background" or n == "sacrum" or n.startswith("vertebrae_") for n in names), names
    net = p.network
    net.load_state_dict(p.list_of_parameters[0])
    if hasattr(net, "decoder"):
        net.decoder.deep_supervision = False
    net = Parts(net, which).eval()
    x = torch.randn(1, 1, 128, 128, 128)
    with torch.no_grad():
        want = net(x)
        torch.onnx.export(net, (x,), out, input_names=["scan"], output_names=["parts"], opset_version=17, dynamo=False)
    halve(out)
    import onnxruntime as ort
    got = torch.from_numpy(ort.InferenceSession(out, providers=["CPUExecutionProvider"]).run(None, {"scan": x.numpy()})[0])
    print("largest difference from PyTorch:", float((got - want).abs().max()), "| same part:", float((got.argmax(1) == want.argmax(1)).float().mean()))


if __name__ == "__main__":
    main(*sys.argv[1:4])
