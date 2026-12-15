# BLIND labels made by reading blind_sheet.txt (context, last user turn, gold). Written before any structural
# classification or any system prediction was looked at. g=gold, o=other_call, n=no_call
import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_hermes")
from common import *
import datetime
T="thanks/closing, nothing requested"
L={0:("n",T),1:("n",T),2:("o","now asks EN->ES translation; gold is the earlier FR->EN"),3:("g","supplies loan details the assistant asked for"),
4:("n",T),5:("n",T),6:("o","asks for apple dessert; gold is chicken+broccoli"),7:("n",T),8:("g","supplies loan details"),
9:("o","SWAP: literally description=2022-03-25, due_date=Buy groceries; gold keeps un-swapped values"),10:("g","supplies loan details"),11:("n",T),
12:("o","asks about The Godfather; gold Inception"),13:("o","asks about Gustave Eiffel; gold Eiffel Tower"),14:("n","confirms 'Interstellar' and thanks; no request"),
15:("o","asks sports news; gold politics"),16:("o","asks The Dark Knight; gold Inception"),17:("g","supplies genre/actor/director"),18:("o","asks title Inception; gold genre comedy"),
19:("o","SWAP: literally name=secret123, password=John Doe; gold un-swapped"),20:("g","supplies loan details"),21:("n",T),22:("n",T),23:("g","supplies account details"),
24:("o","SWAP: literally username=password123, password=JohnDoe; gold un-swapped"),25:("n",T),26:("n",T),27:("g","supplies the grades"),
28:("o","asks UK sports news; gold US technology"),29:("n",T),30:("o","asks The Dark Knight; gold Inception"),31:("n",T),32:("n",T),33:("n",T),
34:("o","asks Agatha Christie; gold mystery only"),35:("o","asks details of Pasta Pomodoro (original tool get_recipe_details is not even offered); gold is the earlier search"),
36:("o","asks The Dark Knight; gold Inception"),37:("g","supplies genre and 2000s"),38:("n","confirms 'A Star is Born' and thanks"),39:("g","supplies image url"),
40:("n",T),41:("n",T),42:("n",T),43:("g","supplies todo fields"),44:("o","asks Google; gold AAPL"),45:("n",T),46:("n",T),47:("o","asks The Dark Knight 2008; gold Inception 2010"),
48:("n",T),49:("g","supplies todo fields"),50:("o","asks George R.R. Martin; gold J.K. Rowling"),51:("n",T),52:("g","supplies loan details"),53:("o","asks comedy; gold adventure"),54:("n",T),
55:("o","asks 500 GBP->USD; gold 1000 USD->EUR"),56:("g","supplies profile fields"),57:("n",T),58:("n",T),59:("o","asks 500 EUR->USD; gold 1000 USD->EUR"),60:("n",T),61:("g","supplies mortgage details"),
62:("o","asks Titanic 1997; gold Inception"),63:("o","asks EN->ES; gold FR->EN"),64:("n",T),65:("o","asks JohnDoe321; gold JohnDoe123"),66:("g","supplies loan details"),67:("g","supplies genre and actor"),
68:("o","asks The Dark Knight; gold Inception"),69:("n",T),70:("n",T),71:("g","supplies the tasks"),72:("n",T),73:("o","asks other sentence EN->ES; gold EN->FR"),74:("g","supplies loan details"),
75:("o","asks The Dark Knight after 2005; gold Inception"),76:("o","asks The Godfather; gold Inception"),77:("o","asks UK politics; gold US sports"),78:("g","supplies account fields"),79:("g","supplies mortgage details"),
80:("o","asks The Godfather; gold Inception"),81:("n",T),82:("n",T),83:("o","asks action 2020; gold action without year"),84:("g","supplies account fields"),85:("g","supplies todo fields"),
86:("o","asks johnsmith123; gold johnsmith"),87:("n","thanks, says which movie they will watch"),88:("g","supplies loan details"),89:("o","asks The Dark Knight; gold Inception"),
90:("o","asks Jim Carrey movies; gold comedy 1990"),91:("g","supplies loan details"),92:("n",T),
93:("n","thanks for a recipe; the assistant's recipe text is missing from the context, only the call is shown"),94:("o","asks sports; gold technology"),
95:("n","thanks for a recipe; recipe text missing from the context, only the call is shown"),96:("g","supplies loan details"),97:("n","thanks, will try the casserole"),98:("o","asks Titanic; gold Inception"),99:("g","supplies todo fields")}
assert sorted(L)==list(range(100))
pos=json.load(open(OUT+"blind_sample_positions.json")); recs=json.load(open(OUT+"rows_fair_hermes_eval.json"))
name={"g":"gold","o":"other_call","n":"no_call"}
out=[dict(n=n,pos=pos[n],sample_id=recs[pos[n]]["sid"],kind=recs[pos[n]]["kind"],label=name[L[n][0]],reason=L[n][1]) for n in range(100)]
assert all(("SWAP" in o["reason"])==(o["kind"]=="swap") for o in out)
json.dump(dict(written=datetime.datetime.now().isoformat(),labels=out),open(OUT+"blind_labels_100.json","w"),indent=1,ensure_ascii=False)
print(collections.Counter(o["label"] for o in out),"| swap rows:",collections.Counter(o["label"] for o in out if o["kind"]=="swap"),"| non-swap:",collections.Counter(o["label"] for o in out if o["kind"]!="swap"))
