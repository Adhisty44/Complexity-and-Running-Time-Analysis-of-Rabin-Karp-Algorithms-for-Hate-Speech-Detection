def clean_karakter(text):
    text = text.lower()
    karakter_yang_dihapus = ['.', ',', '!', '?', ';', ':', '"', "'", '(', ')', '[', ']', '{', '}', '-', '_', '/', '\\', '|', '@', '#', '$', '%', '^', '&', '*', '+', '=', '<', '>', '~']
    hasil = ""

    for karakter in text:
        if karakter not in karakter_yang_dihapus:
            hasil += ""
        else:
            hasil += karakter

        hasil = " ".join(hasil.split())

    return hasil

text = "AUNAL BAWOK , dengan beberapa karakter yang harus dihapus! Apakah Anda siap untuk membersihkannya?"
hasil_bersih = clean_karakter(text)


import csv

def clean_karakter(text):
    if text is None:
        return ""

    text = text.lower()

    karakter_yang_dihapus = ['.', ',', '!', '?', ';', ':', '"', "'", '(', ')', '[', ']', '{', '}', '-', '_', '/', '\\', '|', '@', '#', '$', '%', '^', '&', '*', '+', '=', '<', '>', '~']
    hasil = ""
    for karakter in text:
        if karakter not in karakter_yang_dihapus:
            hasil += karakter
        else:
            hasil += " "

    hasil = " ".join(hasil.split())
    return hasil    



def clean_dataset_tweet():
    with open('data.csv', 'r', encoding='utf-8') as file:
        reader = csv.reader(file)
        next(reader)  # Skip header row
        cleaned_data = []
        for row in reader:
            tweet = row[0]  # Assuming the tweet is in the first column
            cleaned_tweet = clean_karakter(tweet)
            cleaned_data.append([cleaned_tweet])