import csv
import hashlib
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def load_responses(file_path):
    responses = []
    with open(file_path, newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            responses.append(row["Response"])
    return responses

def hash_check(responses):
    """Check how many responses are byte-for-byte identical."""
    hashes = [hashlib.md5(r.encode("utf-8")).hexdigest() for r in responses]
    count = Counter(hashes)
    unique = len(count)
    print(f"🔎 Exact Match Check: {unique} unique responses out of {len(responses)}")
    for h, c in count.most_common():
        print(f"   - {c} occurrences of one variant")
    return unique

def similarity_check(responses):
    """Check average cosine similarity between all responses."""
    vectorizer = TfidfVectorizer().fit_transform(responses)
    similarity_matrix = cosine_similarity(vectorizer)

    # Take upper triangle (excluding diagonal) for pairwise avg
    sims = similarity_matrix[np.triu_indices(len(responses), k=1)]
    avg_sim = np.mean(sims)
    min_sim = np.min(sims)
    max_sim = np.max(sims)
    print(f"📊 Similarity Check:")
    print(f"   - Avg similarity: {avg_sim:.4f}")
    print(f"   - Min similarity: {min_sim:.4f}")
    print(f"   - Max similarity: {max_sim:.4f}")

def main():
    file_path = "bermuda_triangle_responses.csv"
    responses = load_responses(file_path)

    print(f"Loaded {len(responses)} responses from {file_path}")
    unique = hash_check(responses)
    similarity_check(responses)

if __name__ == "__main__":
    main()
