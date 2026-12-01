import pandas as pd 
from pathlib import Path
import csv #mikel embotttt

PATH = Path("datasets")
kamuslay = pd.read_csv(PATH / "new_kamusalay.csv", encoding="utf-8", header=None)



class preprocessing:

    def __init__(self):
        self.slang_dict = {
            "gk": "tidak",
            "ga": "tidak",
            "gak": "tidak",
            "tdk": "tidak",
            "td": "tidak",
            "gpp": "tidak apa-apa",
            "gpp deh": "tidak apa-apa deh",
            "gpp aja": "tidak apa-apa saja",
            "gpp kok": "tidak apa-apa kok",
            "gpp sih": "tidak apa-apa sih",
            "kyk": "kayak",
            "ks": "kekerasan seksual",
            "krn": "karena",
            "skrg": "sekarang", }

            
        self.full_dictionary  = dict(zip(kamuslay[0].astype(str), kamuslay[1].astype(str)))
        self.full_dictionary.update(self.slang_dict)  
        self.full_dictionary

    def clean_karakter(self, text):
        if text is None:
            return ""

        text = str(text).lower()

        karakter_yang_dihapus = ['.', ',', '!', '?', ';', ':', '"', "'",
                                  '(', ')', '[', ']', '{', '}', '-', '_', '/', '\\', 
                                  '|', '@', '#', '$', '%', '^', '&', '*', '+', '=', '<', '>', '~']
        hasil = ""
        for karakter in text:
            if karakter not in karakter_yang_dihapus:
                hasil += karakter
            else:
                hasil += " "

        hasil_sk = " ".join(hasil.split()) 
        return hasil_sk    


    
    def slang_cleaned(self, text):
        words = str(text).split()

        cleaned_words = []
        for word in words:
            if word in self.full_dictionary:
                cleaned_words.append(self.full_dictionary[word])
            else:
                cleaned_words.append(word)

        return " ".join(cleaned_words)

    

