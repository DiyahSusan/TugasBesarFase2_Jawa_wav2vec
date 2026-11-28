import jiwer
from importlib.metadata import version
from dataclasses import dataclass , field

OP_CORRECT = "C"
OP_SUBSTITUTION = "S"
OP_DELETION = "D"
OP_INSERTION = "I"
COUNT_KEYS = ["ref_words" , "word_hits" , "word_sub" , "word_del" , "word_ins" , "word_errors" , "ref_chars" , "char_sub" , "char_del" , "char_ins" , "char_errors"]

@dataclass
class Alignment :
    hits : int = 0
    substitutions : int = 0
    deletions : int = 0
    insertions : int = 0
    ops : list[tuple[str , str | None , str | None]] = field(default_factory = list)

    @property
    def errors(self) -> int :
        return self.substitutions + self.deletions + self.insertions

    @property
    def ref_length(self) -> int :
        return self.hits + self.substitutions + self.deletions

    @property
    def error_rate(self) -> float :
        return error_rate(self.errors , self.ref_length)

def error_rate(errors : int , ref_length : int) -> float :
    if (ref_length == 0) :
        return 0.0 if (errors == 0) else float("inf")
    return errors / ref_length

def align_sequences(ref : list[str] , hyp : list[str]) -> Alignment :
    n , m = len(ref) , len(hyp)
    cost = [[0] * (m + 1) for (_) in range (n + 1)]
    hits = [[0] * (m + 1) for (_) in range (n + 1)]
    for (i) in range (1 , n + 1) :
        cost[i][0] = i
    for (j) in range (1 , m + 1) :
        cost[0][j] = j
    for (i) in range (1 , n + 1) :
        for (j) in range (1 , m + 1) :
            match = (ref[i - 1] == hyp[j - 1])
            candidates = [
                (cost[i - 1][j - 1] + (0 if (match) else 1) , hits[i - 1][j - 1] + (1 if (match) else 0)) ,
                (cost[i - 1][j] + 1 , hits[i - 1][j]) ,
                (cost[i][j - 1] + 1 , hits[i][j - 1]) ,
            ]
            cost[i][j] , hits[i][j] = min(candidates , key = lambda item : (item[0] , -item[1]))
    result = Alignment()
    i , j = n , m
    while ((i > 0) or (j > 0)) :
        if ((i > 0) and (j > 0)) :
            match = (ref[i - 1] == hyp[j - 1])
            if ((cost[i][j] == cost[i - 1][j - 1] + (0 if (match) else 1)) and (hits[i][j] == hits[i - 1][j - 1] + (1 if (match) else 0))) :
                if (match) :
                    result.hits += 1
                    result.ops.append((OP_CORRECT , ref[i - 1] , hyp[j - 1]))
                else :
                    result.substitutions += 1
                    result.ops.append((OP_SUBSTITUTION , ref[i - 1] , hyp[j - 1]))
                i , j = i - 1 , j - 1
                continue
        if ((i > 0) and (cost[i][j] == cost[i - 1][j] + 1) and (hits[i][j] == hits[i - 1][j])) :
            result.deletions += 1
            result.ops.append((OP_DELETION , ref[i - 1] , None))
            i -= 1
        else :
            result.insertions += 1
            result.ops.append((OP_INSERTION , None , hyp[j - 1]))
            j -= 1
    result.ops.reverse()
    return result

def align_words(ref : str , hyp : str) -> Alignment :
    return align_sequences(ref.split() , hyp.split())

def align_chars(ref : str , hyp : str) -> Alignment :
    return align_sequences(list(" ".join(ref.split())) , list(" ".join(hyp.split())))

def wer(ref : str , hyp : str) -> float :
    return align_words(ref , hyp).error_rate

def cer(ref : str , hyp : str) -> float :
    return align_chars(ref , hyp).error_rate

def utterance_metrics(ref : str , hyp : str) -> tuple[dict , Alignment] :
    words = align_words(ref , hyp)
    chars = align_chars(ref , hyp)
    row = {
        "ref_words" : words.ref_length ,
        "word_hits" : words.hits ,
        "word_sub" : words.substitutions ,
        "word_del" : words.deletions ,
        "word_ins" : words.insertions ,
        "word_errors" : words.errors ,
        "ref_chars" : chars.ref_length ,
        "char_sub" : chars.substitutions ,
        "char_del" : chars.deletions ,
        "char_ins" : chars.insertions ,
        "char_errors" : chars.errors ,
        "wer" : words.error_rate ,
        "cer" : chars.error_rate ,
    }
    return row , words

def aggregate_counts(rows : list[dict]) -> dict :
    totals = {key : int(sum(int(row[key]) for (row) in (rows))) for (key) in (COUNT_KEYS)}
    totals["n_utterances"] = len(rows)
    totals["wer"] = error_rate(totals["word_errors"] , totals["ref_words"])
    totals["cer"] = error_rate(totals["char_errors"] , totals["ref_chars"])
    return totals

def corpus_metrics(refs : list[str] , hyps : list[str]) -> dict :
    if (len(refs) != len(hyps)) :
        raise ValueError(f"Jumlah referensi ({len(refs)}) dan hipotesis ({len(hyps)}) tidak sama.")
    return aggregate_counts([utterance_metrics(ref , hyp)[0] for (ref , hyp) in (zip(refs , hyps))])

def jiwer_corpus_metrics(refs : list[str] , hyps : list[str]) -> dict :
    return {"jiwer_version" : version("jiwer") , "wer" : float(jiwer.wer(refs , hyps)) , "cer" : float(jiwer.cer(refs , hyps))}
