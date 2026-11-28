import re
import unicodedata
import pandas as pd

APOSTROPHES = {"'" , "’" , "‘" , "ʼ" , "`" , "´"}
ONES = ["nol" , "siji" , "loro" , "telu" , "papat" , "lima" , "enem" , "pitu" , "wolu" , "sanga"]
TEENS = {10 : "sepuluh" , 11 : "sewelas" , 12 : "rolas" , 13 : "telulas" , 14 : "patbelas" , 15 : "limalas" , 16 : "nembelas" , 17 : "pitulas" , 18 : "wolulas" , 19 : "sangalas"}
TWENTIES = {20 : "rong puluh" , 21 : "selikur" , 22 : "rolikur" , 23 : "telulikur" , 24 : "patlikur" , 25 : "selawe" , 26 : "nemlikur" , 27 : "pitulikur" , 28 : "wolulikur" , 29 : "sangalikur"}
TENS = {3 : "telung puluh" , 4 : "patang puluh" , 5 : "seket" , 6 : "sewidak" , 7 : "pitung puluh" , 8 : "wolung puluh" , 9 : "sangang puluh"}
PREFIX = {2 : "rong" , 3 : "telung" , 4 : "patang" , 5 : "limang" , 6 : "nem" , 7 : "pitung" , 8 : "wolung" , 9 : "sangang"}
THOUSAND_SEPARATOR = re.compile(r"(?<!\d)\d{1,3}(?:\.\d{3})+(?!\d)")
LETTER_DIGIT_BOUNDARY = re.compile(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])")
DIGITS = re.compile(r"\d+")

def below_100(n : int) -> str :
    if (n < 10) :
        return ONES[n]
    if (n < 20) :
        return TEENS[n]
    if (n < 30) :
        return TWENTIES[n]
    tens , ones = divmod(n , 10)
    return TENS[tens] if (ones == 0) else f"{TENS[tens]} {ONES[ones]}"

def below_1000(n : int) -> str :
    hundreds , rest = divmod(n , 100)
    if (hundreds == 0) :
        return below_100(rest)
    head = "satus" if (hundreds == 1) else f"{PREFIX[hundreds]} atus"
    return head if (rest == 0) else f"{head} {below_100(rest)}"

def scaled(count : int , single : str , unit : str) -> str :
    if (count == 1) :
        return single
    return f"{PREFIX[count]} {unit}" if (count in PREFIX) else f"{below_1000(count)} {unit}"

def number_to_words(n : int) -> str :
    if (n > 999_999_999) :
        return " ".join(ONES[int(digit)] for (digit) in (str(n)))
    if (n < 1000) :
        return below_1000(n)
    if (n < 1_000_000) :
        count , rest = divmod(n , 1000)
        head = scaled(count , "sewu" , "ewu")
        return head if (rest == 0) else f"{head} {below_1000(rest)}"
    count , rest = divmod(n , 1_000_000)
    head = scaled(count , "sayuta" , "yuta")
    return head if (rest == 0) else f"{head} {number_to_words(rest)}"

def digits_to_words(digits : str) -> str :
    if ((len(digits) > 1) and (digits.startswith("0"))) :
        return " ".join(ONES[int(digit)] for (digit) in (digits))
    return number_to_words(int(digits))

def normalize_for_scoring(text : object) -> str :
    if ((text is None) or (pd.isna(text))) :
        return ""
    value = unicodedata.normalize("NFC" , str(text)).lower()
    value = THOUSAND_SEPARATOR.sub(lambda match : match.group(0).replace("." , "") , value)
    output = []
    for (char) in (value) :
        if (char in APOSTROPHES) :
            output.append("'")
        elif ((unicodedata.category(char)[0] in "PSC") or (char.isspace())) :
            output.append(" ")
        else :
            output.append(char)
    value = LETTER_DIGIT_BOUNDARY.sub(" " , "".join(output))
    value = DIGITS.sub(lambda match : f" {digits_to_words(match.group(0))} " , value)
    return " ".join(token for (token) in (value.split()) if (token.strip("'")))
