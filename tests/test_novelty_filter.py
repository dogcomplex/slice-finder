import pytest
import numpy as np
from slice_finder.novelty_filter import NoveltyFilter

@pytest.fixture
def lsh_novelty_filter_setup():
    # For LSH, threshold is a distance. If 1-J > threshold, then novel.
    # So if J < 1-threshold, it's novel.
    # The LSH internal threshold is for Jaccard SIMILARITY.
    # If LSH Jaccard threshold is T_lsh, then results have J >= T_lsh.
    # We set T_lsh = 1 - config_novelty_distance_threshold.
    # So, if query has J >= 1 - config_novelty_distance_threshold with something, it's NOT novel by LSH query.
    # Then we check if (1 - J_max) > config_novelty_distance_threshold.
    
    # Example: config_novelty_distance_threshold (τ_new) = 0.7
    # LSH Jaccard threshold T_lsh = 1 - 0.7 = 0.3.
    # LSH query returns items with J >= 0.3.
    # If max J among these is J_max = 0.4. Then 1 - J_max = 0.6.
    # Novelty condition: (1 - J_max) > τ_new --> 0.6 > 0.7 is FALSE. So, NOT novel.
    # If J_max = 0.2 (this wouldn't be returned by LSH query if T_lsh=0.3, unless no items meet threshold).
    # If LSH returns empty, it's novel.

    # Using a simple embedding_dim for test, and a specific threshold for predictability.
    # Let novelty_distance_threshold be 0.7. If Jaccard is < 0.3, it is novel.
    filter_instance = NoveltyFilter(method='lsh', threshold=0.7, num_perm=128, embedding_dim=8)
    
    # Dummy embeddings - these need to be carefully chosen for MinHash to give distinct hashes.
    # MinHash is sensitive to the actual values. For dense vectors, this is tricky.
    # The _create_minhash in the code is naive (str(val)).
    # Let's use embeddings that are more like sets of features for more reliable MinHash behavior.
    # Representing features as indices, e.g., [1,0,1,0] could be features 0 and 2 are present.
    # The current _create_minhash uses stringified floats, so exact float values matter.

    # For testing, let's use integer arrays that will be stringified.
    emb_c1 = np.array([1, 2, 3, 4, 5, 0, 0, 0]) # Cluster C1 centroid
    emb_c2 = np.array([6, 7, 8, 9, 10, 0, 0, 0]) # Cluster C2 centroid (distinct from C1)

    filter_instance.add_cluster_representation("C1", emb_c1)
    filter_instance.add_cluster_representation("C2", emb_c2)
    return filter_instance, emb_c1, emb_c2

def test_novelty_filter_lsh_initialization(lsh_novelty_filter_setup):
    filter_instance, _, _ = lsh_novelty_filter_setup
    assert filter_instance.method == 'lsh'
    assert filter_instance.threshold == 0.7
    assert len(filter_instance.known_clusters) == 2 # C1 and C2 added in fixture

def test_lsh_novelty_check_known_similar(lsh_novelty_filter_setup):
    filter_instance, emb_c1, _ = lsh_novelty_filter_setup
    # Query is identical to C1's centroid, Jaccard should be 1.0.
    # (1 - Jaccard) = 0. Threshold is 0.7.  0 > 0.7 is False. -> Not Novel.
    is_novel, nearest_c = filter_instance.check_novelty(emb_c1.copy())
    assert not is_novel
    assert nearest_c == "C1"

    # Query slightly different from C1, but still very similar.
    # J(emb_c1, emb_query_similar_c1) - assume high Jaccard e.g. 0.8
    # (1 - 0.8) = 0.2.  0.2 > 0.7 is False -> Not Novel
    emb_query_similar_c1 = np.array([1, 2, 3, 4, 5, 1, 0, 0]) # shares 5/6 elements if MinHash acts like set
    is_novel, nearest_c = filter_instance.check_novelty(emb_query_similar_c1)
    assert not is_novel 
    assert nearest_c == "C1" # Assuming C1 is closer than C2

def test_lsh_novelty_check_novel(lsh_novelty_filter_setup):
    filter_instance, _, _ = lsh_novelty_filter_setup
    # Query very different from C1 and C2, Jaccard should be low (e.g., < 0.3)
    # (1 - Jaccard) > 0.7. -> Novel
    emb_query_novel = np.array([100, 101, 102, 103, 104, 105, 106, 107])
    is_novel, nearest_c = filter_instance.check_novelty(emb_query_novel)
    assert is_novel
    assert nearest_c is None

def test_lsh_novelty_check_with_empty_filter():
    empty_filter = NoveltyFilter(method='lsh', threshold=0.7, num_perm=128, embedding_dim=8)
    emb_query = np.array([1,2,3,4,5,6,7,8])
    is_novel, nearest_c = empty_filter.check_novelty(emb_query)
    assert is_novel # Novel because no known clusters
    assert nearest_c is None

def test_lsh_add_cluster_representation(lsh_novelty_filter_setup):
    filter_instance, _, _ = lsh_novelty_filter_setup
    emb_c3 = np.array([10, 11, 12, 13, 14, 0, 0, 0])
    filter_instance.add_cluster_representation("C3", emb_c3)
    assert "C3" in filter_instance.known_clusters
    assert len(filter_instance.known_clusters) == 3

    # Test re-adding (should update or be idempotent in effect)
    emb_c3_updated = np.array([10, 11, 12, 13, 15, 0, 0, 0])
    filter_instance.add_cluster_representation("C3", emb_c3_updated)
    assert len(filter_instance.known_clusters) == 3 # Count should not change
    # Further checks might involve querying with something close to emb_c3_updated


# Note: The reliability of these LSH tests depends HEAVILY on the MinHash implementation
# details for dense vectors (the current _create_minhash is naive). For a robust test,
# one would either mock _create_minhash to return predictable MinHash objects, or use
# embeddings that are known to produce specific Jaccard similarities with the naive method.
# The current tests assume the stringification of integer arrays provides somewhat sensible hashing for MinHash.

def test_faiss_not_implemented():
    with pytest.raises(NotImplementedError):
        NoveltyFilter(method='faiss_ivfpq')

def test_unsupported_method():
    with pytest.raises(ValueError):
        NoveltyFilter(method='unknown_method') 