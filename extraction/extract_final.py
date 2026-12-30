"""Open-vocabulary finding extraction from one-eye fundus exam notes with a local LLM (vLLM).
Each field (disc, macula, vessels, periphery) is read on its own; identical field texts are read once. The note text is not changed."""
import argparse, json, time, os, re
p = argparse.ArgumentParser(); p.add_argument("--model"); p.add_argument("--inp"); p.add_argument("--out")
p.add_argument("--mem", type=float, default=0.3); a = p.parse_args()
VOCAB = ["drusen", "retinal hemorrhage", "microaneurysms", "hard exudates", "cotton wool spots", "neovascularization", "macular edema",
         "glaucomatous cupping", "peripapillary atrophy", "vascular attenuation", "vessel tortuosity", "retinal vein occlusion",
         "retinal artery occlusion", "retinal detachment", "retinal tear or hole", "laser photocoagulation scars", "chorioretinal scar",
         "myelinated nerve fibers", "pigmentary changes", "epiretinal membrane", "optic disc pallor", "tilted disc"]
INSTR = (
    "You read ONE field of an ophthalmologist's dilated fundus exam note for one eye. The field is the optic disc, the macula, the retinal vessels or "
    "the retinal periphery. List EVERY abnormal finding written in it, including mild, trace, rare or few ones. Return JSON only: {\"findings\": [...]}. Each item has:\n"
    "- term: the finding. If it is one of the vocabulary entries below, copy that entry exactly. Otherwise write a short standard ophthalmic name in "
    "lower case with abbreviations expanded. The term must name what the evidence words say and nothing else.\n"
    "- subtype: the specific kind when the text gives one (dot-blot, flame, soft, horseshoe tear, branch, central, tractional, PRP, focal), else an empty string.\n"
    "- status: present (it is in the eye now, including stable, improved, improving, less, old or chronic findings that are still there), "
    "absent (the text says it is not there), historical (the text says it has resolved, regressed fully, or been repaired or removed), "
    "or uncertain (possible, suspected, questionable, '?', 'vs', rule out).\n"
    "- evidence: the exact words copied from the text for this one finding, as short as possible.\n"
    "Rules:\n"
    "1. One item per finding. When a phrase names several findings, give one item for each, each with its own short evidence: "
    "'edema with hemes and exudates' gives macular edema, retinal hemorrhage and hard exudates; 'DBH/MA' gives retinal hemorrhage and microaneurysms.\n"
    "2. Never list normal descriptions: normal, flat, attached, sharp, pink, healthy rim, clear, intact, good reflex, within normal limits, a plain "
    "cup-to-disc ratio, or comments on the quality of the view.\n"
    "3. A negation covers the whole list that follows it: 'no holes, tears or detachment' gives an absent retinal tear or hole and an absent retinal "
    "detachment. '(-)' means no. List an absent finding only when it is a vocabulary entry.\n"
    "4. Do not repeat an item.\n"
    "5. Use a vocabulary entry only when the finding is that entity. Different things keep their own name: drusen (hard or soft) are drusen and never "
    "hard exudates; subretinal fluid, pigment epithelial detachment, macular hole, atrophy, lattice degeneration, nevus, telangiectasia, IRMA, "
    "collateral or shunt vessels, vessel sheathing, sclerotic vessels, AV nicking, fibrosis, vitreous hemorrhage, disc hemorrhage, disc edema, "
    "white dots or flecks, choroidal neovascular membrane and posterior vitreous detachment are separate findings that are not in the vocabulary.\n"
    "6. Kinds of a vocabulary entry use the entry as term and the kind as subtype: heme, dot-blot, intraretinal, flame, preretinal and subretinal "
    "hemorrhage are retinal hemorrhage; exudates, lipid and circinate exudates are hard exudates; NVD, NVE, NV are neovascularization; CME, DME, "
    "macular thickening and macular edema are macular edema; cupping, cupped, deep or large cup are glaucomatous cupping; attenuated or narrowed "
    "vessels are vascular attenuation; tortuous vessels are vessel tortuosity; BRVO, CRVO, HRVO are retinal vein occlusion; BRAO, CRAO are retinal "
    "artery occlusion; RD, TRD and tractional, serous or rhegmatogenous detachment are retinal detachment; hole, tear, break, HST, operculum are "
    "retinal tear or hole; PRP, panretinal, focal, grid or barrier laser, laser scars and retinopexy are laser photocoagulation scars; CR scar and "
    "chorioretinal scar are chorioretinal scar (a laser scar is not); RPE changes, mottling, pigment clumping and bone spicules are pigmentary "
    "changes; ERM is epiretinal membrane; PPA is peripapillary atrophy; pallor or pale disc is optic disc pallor; myelinated or medullated nerve "
    "fiber layer is myelinated nerve fibers; tilted disc or tilt is tilted disc; MA or MAs are microaneurysms; CWS are cotton wool spots.\n"
    "7. A repaired detachment with the retina now attached is a historical retinal detachment. A lasered tear is a present retinal tear or hole plus "
    "present laser photocoagulation scars.\n"
    "8. Do not add anything that is not written in the text. If nothing abnormal is written, return {\"findings\": []}.\n"
    "Vocabulary: " + "; ".join(VOCAB))
def it(t, s, st, e): return {"term": t, "subtype": s, "status": st, "evidence": e}
EX = [("macula", "flat, few small drusen, trace ERM", [it("drusen", "", "present", "few small drusen"), it("epiretinal membrane", "", "present", "trace ERM")]),
      ("periphery", "no holes, tears or RD", [it("retinal tear or hole", "", "absent", "no holes, tears"), it("retinal detachment", "", "absent", "no holes, tears or RD")]),
      ("disc", "mild cupping, mild PPA, slightly tilted, c/d 0.6", [it("glaucomatous cupping", "", "present", "mild cupping"), it("peripapillary atrophy", "", "present", "mild PPA"), it("tilted disc", "", "present", "slightly tilted")]),
      ("macula", "temporal edema with hemes and exudates, large hard drusen, DBH/MA, no CWS", [
          it("macular edema", "", "present", "temporal edema"), it("retinal hemorrhage", "", "present", "hemes"), it("hard exudates", "", "present", "exudates"),
          it("drusen", "hard", "present", "large hard drusen"), it("retinal hemorrhage", "dot-blot", "present", "DBH"), it("microaneurysms", "", "present", "MA"),
          it("cotton wool spots", "", "absent", "no CWS")]),
      ("vessels", "attenuated, sclerotic arterioles, improved tortuosity, old BRVO, ?NVE, (-) NVD", [
          it("vascular attenuation", "", "present", "attenuated"), it("sclerotic vessels", "", "present", "sclerotic arterioles"),
          it("vessel tortuosity", "", "present", "improved tortuosity"), it("retinal vein occlusion", "branch", "present", "old BRVO"),
          it("neovascularization", "", "uncertain", "?NVE")]),
      ("periphery", "attached, s/p SB for RD, HST at 3:00 with good laser barricade, lattice inferiorly, CR scar temporally, RPE changes, resolved IRH", [
          it("retinal detachment", "", "historical", "s/p SB for RD"), it("retinal tear or hole", "horseshoe tear", "present", "HST at 3:00"),
          it("laser photocoagulation scars", "barrier", "present", "good laser barricade"), it("lattice degeneration", "", "present", "lattice inferiorly"),
          it("chorioretinal scar", "", "present", "CR scar temporally"), it("pigmentary changes", "", "present", "RPE changes"),
          it("retinal hemorrhage", "intraretinal", "historical", "resolved IRH")]),
      ("macula", "SRF in temporal macula, PED, few yellow flecks", [it("subretinal fluid", "", "present", "SRF in temporal macula"),
          it("pigment epithelial detachment", "", "present", "PED"), it("retinal flecks", "", "present", "few yellow flecks")]),
      ("vessels", "normal course and caliber", [])]
item = {"type": "object",
        "properties": {"term": {"type": "string", "maxLength": 60}, "subtype": {"type": "string", "maxLength": 40},
                       "status": {"type": "string", "enum": ["present", "absent", "historical", "uncertain"]},
                       "evidence": {"type": "string", "maxLength": 160}},
        "required": ["term", "subtype", "status", "evidence"], "additionalProperties": False}
SCHEMA = {"type": "object", "properties": {"findings": {"type": "array", "items": item, "maxItems": 16}}, "required": ["findings"], "additionalProperties": False}
LAB = {"disc": "disc", "macula": "macula", "vessels": "vessels", "periph": "periphery"}
TRIVIAL = re.compile(r"^\s*(normal|wnl|within normal limits|flat|attached|sharp|pink|clear|intact|healthy|unremarkable)?\s*[.;,]?\s*$", re.I)
rows = [json.loads(l) for l in open(a.inp)]
done = set(json.loads(l)["id"] for l in open(a.out)) if os.path.exists(a.out) else set()
rows = [r for r in rows if r["id"] not in done]
tasks = {}
for r in rows:
    for k in LAB:
        t = (r[k] or "").strip()
        if t and not TRIVIAL.match(t): tasks.setdefault((LAB[k], t), None)
keys = list(tasks); print("notes", len(rows), "unique non-trivial field texts", len(keys), flush=True)
from vllm import LLM, SamplingParams
llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=a.mem, max_model_len=4096, seed=0, enforce_eager=True)
try:
    from vllm.sampling_params import StructuredOutputsParams
    sp = SamplingParams(temperature=0, max_tokens=700, structured_outputs=StructuredOutputsParams(json=SCHEMA))
except Exception:
    from vllm.sampling_params import GuidedDecodingParams
    sp = SamplingParams(temperature=0, max_tokens=700, guided_decoding=GuidedDecodingParams(json=SCHEMA))
q = lambda reg, t: f"Field: {reg}\nText: {t}"
SHOTS = []
for k, (reg, t, ans) in enumerate(EX):
    SHOTS += [{"role": "user", "content": (INSTR + "\n\n" if k == 0 else "") + q(reg, t)}, {"role": "assistant", "content": json.dumps({"findings": ans})}]
kw = {"enable_thinking": False} if "qwen" in a.model.lower() else {}
t0 = time.time(); bad = 0
C1 = a.out + ".pass1.jsonl"; C2 = a.out + ".pass2.jsonl"
if os.path.exists(C1):
    for l in open(C1):
        try: d = json.loads(l)
        except Exception: continue
        if (d["r"], d["t"]) in tasks: tasks[(d["r"], d["t"])] = (d["F"], d["n"])
keys = [k for k in keys if tasks[k] is None]; print("pass 1 left", len(keys), flush=True)
c1 = open(C1, "a"); os.chmod(C1, 0o600)
for i in range(0, len(keys), 5000):
    ch = keys[i:i + 5000]
    outs = llm.chat([SHOTS + [{"role": "user", "content": q(*k)}] for k in ch], sp, chat_template_kwargs=kw, use_tqdm=False)
    for k, o in zip(ch, outs):
        try: F = json.loads(o.outputs[0].text)["findings"]
        except Exception: F = None; bad += 1
        tasks[k] = (F, len(o.outputs[0].token_ids))
        c1.write(json.dumps({"r": k[0], "t": k[1], "F": F, "n": len(o.outputs[0].token_ids)}) + "\n")
    c1.flush(); print("done", min(i + 5000, len(keys)), "of", len(keys), f"{time.time() - t0:.0f}s", flush=True)
# ---- pass 2: a targeted status question for every vocabulary mention that pass 1 did not list ----
PAT = {"drusen": r"drusen", "retinal hemorrhage": r"\bhemes?\b|\bhems?\b|h/ma|\birhs?\b|\bdbhs?\b|\bhmas?\b|hem+or+h?a?g|blood",
       "microaneurysms": r"\bmas?\b|micro ?aneur|h/ma|\bhmas?\b", "hard exudates": r"exud|\bhes?\b|lipid", "cotton wool spots": r"\bcwss?\b|cotton",
       "neovascularization": r"\bnv[de]?s?\b|neovasc", "macular edema": r"\b[cd]s?me\b|edema|thicken", "glaucomatous cupping": r"cup",
       "peripapillary atrophy": r"\bppa\b|peripapillary atrophy", "vascular attenuation": r"attenuat|narrow", "vessel tortuosity": r"tortuo",
       "retinal vein occlusion": r"[bch]rvo|vein occlusion", "retinal artery occlusion": r"[bc]rao|artery occlusion",
       "retinal detachment": r"\bt?rd\b|detach", "retinal tear or hole": r"tear|hole|break|\bhst\b|opercul",
       "laser photocoagulation scars": r"laser|\bprp\b|photocoag|retinopexy|barricade", "chorioretinal scar": r"scar|\bcrs\b",
       "myelinated nerve fibers": r"myelin|medullat", "pigmentary changes": r"\brpe\b|mottl|spicule|pigment(ary|ation)? ?(change|clump|mottl|deposit|migrat|disturb|alter)|(hyper|hypo|de)pigment|clump",
       "epiretinal membrane": r"\berm\b|epiretinal|pucker|cellophane", "optic disc pallor": r"pallor|\bpale\b", "tilted disc": r"tilt"}
PAT = {k: re.compile(v, re.I) for k, v in PAT.items()}
MASK = {"chorioretinal scar": r"(laser|prp|photocoagulation|panretinal|focal|grid)\s+scar\w*",
        "retinal tear or hole": r"(macular|mac|lamellar|full[- ]thickness|partial[- ]thickness|pseudo)[- ]?holes?|\bftmh\b|\bmh\b",
        "retinal detachment": r"(pigment )?epithelial detach\w*|vitreous detach\w*|\bped\b|\bpvd\b",
        "neovascularization": r"(choroidal|subretinal) neovasc\w*( membranes?)?|\bcnvm?\b",
        "retinal hemorrhage": r"vitreous hem\w*|\bvh\b", "pigmentary changes": r"(pigment )?epithelial detach\w*"}
MASK = {k: re.compile(v, re.I) for k, v in MASK.items()}
def hit(term, t):
    return bool(PAT[term].search(MASK[term].sub(" ", t) if term in MASK else t))
ONLY = {"retinal tear or hole": "periphery", "macular edema": "macula", "glaucomatous cupping": "disc", "peripapillary atrophy": "disc", "optic disc pallor": "disc", "tilted disc": "disc"}
INSTR2 = (
    "You read ONE field of an ophthalmologist's dilated fundus exam note for one eye and answer about ONE finding. Return JSON only with:\n"
    "- status: present (the text says this finding is in the eye now, including mild, trace, stable, improved or old ones that are still there), "
    "absent (the text says it is not there; a negation covers the whole list that follows it, and '(-)' means no), "
    "historical (the text says it has resolved, fully regressed or been repaired), uncertain (possible, suspected, '?', 'vs', rule out), "
    "or not_mentioned (the text does not talk about this finding; a different finding with a similar word does not count).\n"
    "- subtype: the specific kind when the text gives one, else an empty string.\n"
    "- evidence: the exact words copied from the text that the answer rests on, as short as possible; empty for not_mentioned.\n"
    "What counts: " + INSTR.split("6. ")[1].split("7. ")[0] +
    "What does not count: drusen are not hard exudates; subretinal fluid, pigment epithelial detachment and disc edema are not macular edema; "
    "posterior vitreous detachment (PVD) is not retinal detachment; a macular hole is not a retinal tear or hole; telangiectasia, IRMA, collaterals and "
    "choroidal neovascular membrane are not neovascularization; sclerotic vessels, sheathing and AV nicking are not vascular attenuation; a laser scar is "
    "laser photocoagulation scars and not chorioretinal scar; pigmented lattice, a pigmented nevus or tumor are not pigmentary changes; a plain "
    "cup-to-disc ratio is not glaucomatous cupping.")
def an(st, sub, e): return {"status": st, "subtype": sub, "evidence": e}
EX2 = [("periphery", "No retinal tears, holes, or detachment", "retinal detachment", an("absent", "", "No retinal tears, holes, or detachment")),
       ("disc", "Normal, small PPA", "peripapillary atrophy", an("present", "", "small PPA")),
       ("macula", "large hard drusen, RPE changes", "hard exudates", an("not_mentioned", "", "")),
       ("vessels", "attenuated, ?NVE vs IRMA superiorly", "neovascularization", an("uncertain", "", "?NVE vs IRMA superiorly")),
       ("periphery", "HST at 9 o'clock with good laser surround, attached", "laser photocoagulation scars", an("present", "barrier", "good laser surround")),
       ("macula", "CWS resolved, few MA, tr erm", "cotton wool spots", an("historical", "", "CWS resolved")),
       ("macula", "CWS resolved, few MA, tr erm", "epiretinal membrane", an("present", "", "tr erm")),
       ("periphery", "PVD, pigmented lattice inferiorly, no tears", "retinal detachment", an("not_mentioned", "", "")),
       ("periphery", "360 PRP, s/p SB for RD, retina attached", "retinal detachment", an("historical", "", "s/p SB for RD")),
       ("macula", "exudates, DBH", "hard exudates", an("present", "", "exudates")),
       ("vessels", "No HMAs, exudates, CWS, IRMA, or NV", "hard exudates", an("absent", "", "No HMAs, exudates")),
       ("disc", "PPA, no edema, pallor or hemorrhage", "optic disc pallor", an("absent", "", "no edema, pallor")),
       ("periphery", "PRP scars 360, pigmented lattice", "chorioretinal scar", an("not_mentioned", "", ""))]
SCH2 = {"type": "object", "properties": {"status": {"type": "string", "enum": ["present", "absent", "historical", "uncertain", "not_mentioned"]},
        "subtype": {"type": "string", "maxLength": 40}, "evidence": {"type": "string", "maxLength": 160}},
        "required": ["status", "subtype", "evidence"], "additionalProperties": False}
try: sp2 = SamplingParams(temperature=0, max_tokens=120, structured_outputs=StructuredOutputsParams(json=SCH2))
except Exception: sp2 = SamplingParams(temperature=0, max_tokens=120, guided_decoding=GuidedDecodingParams(json=SCH2))
q2 = lambda reg, t, term: f"Field: {reg}\nText: {t}\nFinding: {term}"
SH2 = []
for k, (reg, t, term, ans) in enumerate(EX2):
    SH2 += [{"role": "user", "content": (INSTR2 + "\n\n" if k == 0 else "") + q2(reg, t, term)}, {"role": "assistant", "content": json.dumps(ans)}]
todo = []
for (reg, t), (F, _) in tasks.items():
    have = {re.sub(r"\s+", " ", x["term"].lower()).strip() for x in (F or [])}
    for term, rx in PAT.items():
        if term in have or (term in ONLY and ONLY[term] != reg) or not hit(term, t): continue
        todo.append((reg, t, term))
extra = {}; bad2 = 0; seen2 = set()
def add2(k, r2):
    if r2["status"] != "not_mentioned" and (r2["status"] == "absent" or hit(k[2], r2["evidence"])):
        extra.setdefault((k[0], k[1]), []).append({"term": k[2], "subtype": r2["subtype"], "status": r2["status"], "evidence": r2["evidence"], "src": "check"})
if os.path.exists(C2):
    for l in open(C2):
        try: d = json.loads(l)
        except Exception: continue
        k = (d["r"], d["t"], d["term"])
        if (k[0], k[1]) in tasks and k not in seen2: seen2.add(k); add2(k, d["a"])
todo = [k for k in todo if k not in seen2]
print("pass 2 questions", len(todo), flush=True); c2 = open(C2, "a"); os.chmod(C2, 0o600)
for i in range(0, len(todo), 10000):
    ch = todo[i:i + 10000]
    outs = llm.chat([SH2 + [{"role": "user", "content": q2(*k)}] for k in ch], sp2, chat_template_kwargs=kw, use_tqdm=False)
    for k, o in zip(ch, outs):
        try: r2 = json.loads(o.outputs[0].text)
        except Exception: bad2 += 1; continue
        add2(k, r2); c2.write(json.dumps({"r": k[0], "t": k[1], "term": k[2], "a": r2}) + "\n")
    c2.flush(); print("pass 2 done", min(i + 10000, len(todo)), f"{time.time() - t0:.0f}s", flush=True)
print("pass 2 added", sum(len(v) for v in extra.values()), "invalid", bad2, flush=True)
for k, v in extra.items(): tasks[k] = ((tasks[k][0] or []) + v, tasks[k][1])
V = set(VOCAB)
with open(a.out, "a") as f:
    for r in rows:
        F = []; ok = True; nt = 0
        for k in LAB:
            t = (r[k] or "").strip()
            if not t or TRIVIAL.match(t): continue
            g, n = tasks[(LAB[k], t)]; nt = max(nt, n)
            if g is None: ok = False; continue
            for x in g:
                term = re.sub(r"\s+", " ", x["term"].lower()).strip()
                F.append({"term": term, "subtype": x["subtype"], "in_vocab": term in V, "status": x["status"], "region": LAB[k], "evidence": x["evidence"], "src": x.get("src", "list")})
        f.write(json.dumps({"id": r["id"], "raw": json.dumps({"findings": F}) if ok else "INVALID", "ntok": nt}) + "\n")
os.chmod(a.out, 0o600); dt = time.time() - t0
print(f"TIMING notes={len(rows)} field_texts={len(keys)} invalid_fields={bad} seconds={dt:.1f} notes_per_s={len(rows) / max(dt, 1e-9):.1f}", flush=True)
