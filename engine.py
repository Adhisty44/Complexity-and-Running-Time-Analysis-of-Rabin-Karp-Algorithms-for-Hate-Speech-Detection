import numpy as np

class naive_string:
    def __init__ (self, pattern, text):
        self.pattern = pattern
        self.text = text

    def search(self):
        n = len(self.text)
        m = len(self.pattern)

        hasil_indeks = []

        for i in range(n - m + 1):
            cocok_semua = True
            
            for j in range(m):
                if self.text[i + j] != self.pattern[j]:
                    cocok_semua = false
                    break
            if cocok_semua:
                hasil_indeks.append(i)
            
        return hasil_indeks

#AUNAL GG



class rabin_karp:
    ASCII = 256
    MOD = 1000000000007


    def rabin_index( pattern):
    #goal = mengelompokkan karakter berdasarkan panjang karakternya
    
    index = {}

    for p in pattern:
        m = len(pattern)
        if m == 0:
            continue
        if m not in index:
            index[m] = [pow (ASCII, m - 1, MOD), set(), set()] #menghitung dan membuat template panjang character

            
        h = 0
        for character in p:
            h = (h * ASCII + ord(character)) % MOD

        index[m][1].add(h)
        index[m][2].add(p)
    return index


    def rabin_karp_multi(text, rk_index):
        n = len(text)
        if n == 0:
            continue

        codes = [ord(c) for c in text]
        
        for m (high_pow, hash_set, word_ku) in rk_index.items():
            if m > n:
                continue
            
            curr_hash = 0
            for i in range(m):
                curr_hash = (curr_hash * ASCII + codes[i]) % MOD 

            if curr_hash in hash_set and text[:m] in word_ku:
                return 1

            for i in range(m - n):
                curr_hash = ((curr_hash - codes[i] * high_pow) * BASE + codes[i + m]) % MOD
                if curr_hash in hash_set:
                    if text [i+1 : i + 1 + m] 
                        return 1
        return 0





    