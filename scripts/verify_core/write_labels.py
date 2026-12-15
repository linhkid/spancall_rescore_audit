"""Labels assigned by reading the sheets, written BEFORE the key or the claims file was opened."""
import json, time
OUT = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/out/verify_core/"
# leaked rows: does the FINAL user turn ask for the stored gold call?
leak_yes = "00 01 04 05 08 10 12 13 14 23 26 28 29".split()
leak = {"L%02d" % i: ("gold_matches_final_turn" if "%02d" % i in leak_yes else "gold_is_an_earlier_request") for i in range(30)}
# swap rows: which argument set does the text state? ('*' the text states both versions, label = the explicit request; 's' = symmetric function / order of mention only)
swap = dict(S00="B*", S01="A", S02="A", S03="A", S04="B*", S05="B", S06="B", S07="A", S08="A", S09="A", S10="A*", S11="B*",
            S12="B", S13="As", S14="As", S15="A", S16="A", S17="A", S18="B", S19="B", S20="Bs", S21="B", S22="A", S23="A")
# clean rows: is the stored gold right? ok / underspecified (value not derivable from the text) / omits_stated_value ; '+shape' = gold nested but schema shown to the models is flat dotted
clean = {"C%02d" % i: "ok" for i in range(40)}
clean.update(C08="underspecified", C24="omits_stated_value", C04="ok+shape", C09="ok+shape", C10="ok+shape")
# disagreement rows: which call answers the request? A / B / both / neither
dis = dict(D00="A", D01="both", D02="A", D03="both", D04="A", D05="A", D06="both", D07="A", D08="B", D09="neither", D10="B", D11="A", D12="both",
           D13="B", D14="A", D15="both", D16="B", D17="B", D18="B", D19="B", D20="A", D21="both", D22="B", D23="B", D24="B", D25="B", D26="A", D27="B",
           D28="A", D29="A", D30="A", D31="B", D32="B", D33="A", D34="B", D35="A", D36="A", D37="B", D38="A", D39="A")
assert len(leak) == 30 and len(swap) == 24 and len(clean) == 40 and len(dis) == 40
json.dump({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "leak": leak, "swap": swap, "clean": clean, "dis": dis}, open(OUT + "labels.json", "w"), indent=1)
print("saved", {k: len(v) for k, v in dict(leak=leak, swap=swap, clean=clean, dis=dis).items()})
