"""My labels for the blind sheet. o = acceptable call for the request, b = borderline, x = not acceptable. Written before unblinding and before the claims file."""
import json
OUT='/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/out/verify_selective/'
L="""1 oo|2 oo|3 oo|4 ox|5 oo|6 oo|7 ox|8 ox|9 oo|10 ox|11 oo|12 xo|13 xo|14 oo|15 ox|16 xo|17 oo|18 bo|19 ox|20 ox|21 ox|22 xo|23 bo|24 ox|25 xo|26 ox
27 ox|28 xo|29 xo|30 xo|31 oo|32 ox|33 oo|34 bo|35 ox|36 ox|37 xo|38 oo|39 ox|40 xo|41 oo|42 xo|43 bo|44 oo|45 ox|46 xo|47 xo|48 ob|49 oo|50 ox|51 xo|52 oo|53 oo
54 oo|55 xo|56 xo|57 oo|58 ox|59 ox|60 ox|61 ox|62 oo|63 ox|64 ob|65 xo|66 xo|67 xo|68 oo|69 xo|70 ox|71 xo|72 ob|73 ox|74 ox|75 xo|76 oo|77 xo|78 xo"""
d={}
for part in L.replace('\n','|').split('|'):
    n,v=part.split(); d[int(n)]=dict(X=v[0],Y=v[1])
assert sorted(d)==list(range(1,79))
json.dump(d,open(OUT+'blind_labels.json','w'),indent=0); print(len(d),'labels written')
