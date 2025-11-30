import pickle

def inspect():
    try:
        with open("vocab.pkl", "rb") as f:
            data = pickle.load(f)
        a_vocab = data['answer_vocab']
        
        print(f"Total Answers in Vocab: {len(a_vocab)}")
        print("\nTop 20 Answers:")
        # Sort by index (which is sorted by frequency usually if built that way)
        # In build_vocabs, we did: enumerate(answer_counter.most_common())
        # So index 0 is most common.
        
        idx2ans = {v: k for k, v in a_vocab.items()}
        for i in range(min(20, len(a_vocab))):
            print(f"{i}: {idx2ans[i]}")
            
        print("\nSearching for 'car':")
        found = False
        for ans in a_vocab.keys():
            if "car" in ans.lower():
                print(f"Found: '{ans}' (Index: {a_vocab[ans]})")
                found = True
        
        if not found:
            print("No answer containing 'car' found.")
            
    except FileNotFoundError:
        print("vocab.pkl not found.")

if __name__ == "__main__":
    inspect()
