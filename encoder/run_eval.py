"""Run eval/linprobe.py or finetune.py of fm-embedding for the encoders in clip_fc/enc (any harvard-eye-clip-*-epN.pth there)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import os, sys, runpy, glob
E = WORK + "external/fm-embedding/eval"; sys.path.insert(0, E); os.chdir(E)
import common
for f in glob.glob(os.environ["FM_ENC_DIR"] + "/*.pth"): common.MODELS[os.path.basename(f)[:-4]] = (common.EVA, 336, common.FUNDUS_MEAN, common.FUNDUS_STD, ("enc",))
script = sys.argv[1]; sys.argv = [script] + sys.argv[2:]; runpy.run_path(os.path.join(E, script), run_name="__main__")
