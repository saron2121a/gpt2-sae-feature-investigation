"""All prompts. Labels describe INTENDED MEANING, never activation.
pos = the property is present (negated / past), neg = matched opposite."""

def _pairs(feature, split, family, rows):
    out = []
    for i, (pos, neg) in enumerate(rows):
        pid = f"{feature}-{split}-{family}-{i}"
        for label, text in (("pos", pos), ("neg", neg)):
            out.append(dict(id=f"{pid}-{label}", feature=feature, split=split,
                            family=family, pair_id=pid, label=label, prompt=text))
    return out

# ---------- negation: positive = negated. Scored: " any" minus " some" ----------
def _did(rows, neg_word):
    return [(f"{s} {neg_word} {v}", f"{s} did {v}") for s, v in rows]

NEGATION = (
    _pairs("negation", "dev", "did_not",
           _did([("Tom","buy"),("Maria","find"),("The man","see"),("My sister","eat"),("The chef","make")], "did not"))
  + _pairs("negation", "dev", "didnt",
           _did([("John","bring"),("Sara","take"),("The boy","want"),("Our teacher","send"),("The farmer","sell")], "didn't"))
    # test family A: same constructions as dev, new subjects and verbs
  + _pairs("negation", "test", "not_contraction",
           _did([("Peter","read"),("The nurse","receive")], "did not")
         + _did([("Anna","hear"),("The driver","need"),("His uncle","borrow")], "didn't"))
    # test family B: "never" does NOT appear in dev
  + _pairs("negation", "test", "never", [
        ("Lucy never wrote", "Lucy sometimes wrote"),
        ("The artist never painted", "The artist sometimes painted"),
        ("My neighbor never grew", "My neighbor sometimes grew"),
        ("The guard never noticed", "The guard sometimes noticed"),
        ("David never ordered", "David sometimes ordered")])
)

# ---------- tense: positive = past. Scored: " was" minus " is" ----------
# Main data marks tense ONLY with the verb (no time words).
def _verb(template, rows):
    return [(template.format(s=s, v=past, n=n), template.format(s=s, v=pres, n=n))
            for s, past, pres, n in rows]

_THAT, _WHEN, _AND = "{s} {v} that the {n}", "When {s} {v}, the {n}", "{s} {v}, and the {n}"

TENSE = (
    _pairs("tense", "dev", "that_clause", _verb(_THAT, [
        ("Tom","noticed","notices","shop"),("Maria","saw","sees","road"),("John","knew","knows","office"),
        ("Sara","felt","feels","room"),("Peter","said","says","school")]))
  + _pairs("tense", "dev", "when_clause", _verb(_WHEN, [
        ("he","arrived","arrives","house"),("she","left","leaves","garden"),("they","spoke","speak","crowd"),
        ("he","woke","wakes","sky"),("she","returned","returns","town")]))
    # test family A: same construction as dev, new verbs and nouns
  + _pairs("tense", "test", "that_clause", _verb(_THAT, [
        ("Anna","realized","realizes","museum"),("David","heard","hears","music"),
        ("Lucy","found","finds","water"),("Mark","thought","thinks","hotel"),
        ("Emma","discovered","discovers","bridge")]))
    # test family B: ", and the" coordination does NOT appear in dev or probes
  + _pairs("tense", "test", "and_clause", _verb(_AND, [
        ("He","smiled","smiles","hall"),("She","waited","waits","market"),
        ("The guide","pointed","points","castle"),("The girl","looked","looks","beach"),
        ("The man","shouted","shouts","station")]))
    # separate comparison (not dev, not held-out statistics): tense signalled by time expressions
  + _pairs("tense", "temporal", "time_expression", [
        (f"{p}, the {n}", f"{q}, the {n}") for p, q, n in [
        ("Last month","This month","museum"),("Last summer","This summer","beach"),
        ("Last year","This year","festival"),("In 1985","Nowadays","factory"),
        ("Previously","Currently","hotel"),("A decade ago","At this moment","library"),
        ("Two years ago","As we speak","airport"),("Five days ago","For the time being","market"),
        ("Three hours ago","At this hour","station"),("A century ago","In this day and age","castle")]])
)

UNRELATED = [dict(id=f"unrelated-{i}", feature="shared", split="unrelated", family="unrelated",
                  pair_id=f"unrelated-{i}", label="unrelated", prompt=p) for i, p in enumerate([
    "The capital of France is", "Water is made of hydrogen and", "She opened the box and found a",
    "The recipe calls for two cups of", "Our favorite color is", "The cat sat on the",
    "To start the car, turn the", "The opposite of hot is", "He plays the guitar in a",
    "The meeting will be held in the"])]

# Confound examples for interpretation only (not in statistics)
PROBES = {
    "negation": [("same meaning, new wording", "Tom made no purchase"),
                 ("same meaning, new wording", "Tom bought nothing"),
                 ("similar wording, different meaning", "Tom not only bought"),
                 ("similar wording, different meaning", "The word \"not\" means")],
    # Tense probes: no ", and the" sentences, so the unseen test construction stays unseen
    "tense": [
        ("past meaning, new wording", "Before you were born, the village"),
        ("past meaning, new wording", "During the Roman Empire, the city"),
        ("past meaning, new wording", "In my grandfather's childhood, the village"),
        ("time word, present tense", "She often talks about yesterday. The"),
        ("time word as a title", "The song called Yesterday"),
        ("time word as a word", "In English, the word yesterday"),
        ("time word, future meaning", "Next year, the"),
        ("past verb, no time word", "The house she built"),
        ("matched present verb", "The house she builds"),
    ],
}

ALL = NEGATION + TENSE + UNRELATED
assert len({r["prompt"] for r in ALL}) == len(ALL), "duplicate prompt"
