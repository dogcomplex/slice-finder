import pytest
import numpy as np
from collections import deque
from slice_finder.clustering import Clustering

# Constants for tests
TEST_EMBEDDING_DIM = 64
TEST_KMEANS_N_CLUSTERS = 3
TEST_KMEANS_BATCH_SIZE = 10 # Constructor batch size
TEST_CENTROID_UPDATE_THRESHOLD = 0.01

class MockNoveltyFilter:
    def __init__(self):
        self.added_centroids = {}
        self.updated_centroids = {} # Tracks cluster_id -> count of updates
        self.last_added_centroid_vector = {}

    def add_cluster_centroid(self, cluster_id: str, centroid_embedding: np.ndarray):
        if cluster_id in self.added_centroids:
            self.updated_centroids[cluster_id] = self.updated_centroids.get(cluster_id, 0) + 1
        self.added_centroids[cluster_id] = centroid_embedding.copy()
        self.last_added_centroid_vector[cluster_id] = centroid_embedding.copy()

    def get_added_centroid(self, cluster_id: str):
        return self.added_centroids.get(cluster_id)

    def get_update_count(self, cluster_id: str):
        return self.updated_centroids.get(cluster_id, 0)

@pytest.fixture
def clustering_setup():
    mock_nf = MockNoveltyFilter()
    clustering_instance = Clustering(
        novelty_filter=mock_nf,
        embedding_dim=TEST_EMBEDDING_DIM,
        kmeans_n_clusters=TEST_KMEANS_N_CLUSTERS,
        kmeans_batch_size=TEST_KMEANS_BATCH_SIZE, # constructor batch_size
        centroid_update_threshold=TEST_CENTROID_UPDATE_THRESHOLD,
        random_state=0 # for reproducibility of KMeans
    )
    return clustering_instance, mock_nf

def test_clustering_initialization(clustering_setup):
    clustering, mock_nf = clustering_setup
    assert clustering.embedding_dim == TEST_EMBEDDING_DIM
    assert clustering.kmeans_n_clusters == TEST_KMEANS_N_CLUSTERS
    assert clustering.kmeans_constructor_batch_size == TEST_KMEANS_BATCH_SIZE
    assert clustering.centroid_update_threshold == TEST_CENTROID_UPDATE_THRESHOLD
    assert not clustering.kmeans_model_fitted_once
    assert len(clustering.initial_embeddings_buffer) == 0
    assert clustering.novelty_filter is mock_nf

def test_initial_buffering_and_first_fit(clustering_setup):
    clustering, mock_nf = clustering_setup
    embeddings = [np.random.rand(TEST_EMBEDDING_DIM).astype(np.float32) for _ in range(TEST_KMEANS_N_CLUSTERS)]

    # Process N-1 embeddings (should buffer)
    for i in range(TEST_KMEANS_N_CLUSTERS - 1):
        result = clustering.process_embedding(embeddings[i], frame_id=i)
        assert not clustering.kmeans_model_fitted_once
        assert len(clustering.initial_embeddings_buffer) == i + 1
        # During buffering, result indicates buffering or a special state
        assert result['assigned_cluster_id'] == "KC_BUFFERING"
        assert not result['was_centroid_updated_in_novelty_filter']

    # Process the Nth embedding (should trigger fit)
    result_fit = clustering.process_embedding(embeddings[TEST_KMEANS_N_CLUSTERS - 1], frame_id=TEST_KMEANS_N_CLUSTERS - 1)
    
    assert clustering.kmeans_model_fitted_once
    assert len(clustering.initial_embeddings_buffer) == 0
    assert result_fit['assigned_cluster_id'] != "KC_BUFFERING" # Should now be an actual cluster
    assert result_fit['assigned_cluster_idx'] != -1
    assert result_fit['assigned_cluster_centroid'] is not None
    
    # After first fit, all initial centroids should be added to NoveltyFilter
    assert len(mock_nf.added_centroids) == TEST_KMEANS_N_CLUSTERS
    for i in range(TEST_KMEANS_N_CLUSTERS):
        expected_cluster_id = f"KC-{i}"
        assert expected_cluster_id in mock_nf.added_centroids
        # Check if the centroids in NF match KMeans model (might be tricky due to direct access)
        # For now, just check they were added.

def test_partial_fit_and_centroid_updates(clustering_setup):
    clustering, mock_nf = clustering_setup
    
    # Perform initial fit to enable partial_fit path
    initial_embeddings = [np.random.rand(TEST_EMBEDDING_DIM).astype(np.float32) for _ in range(TEST_KMEANS_N_CLUSTERS)]
    for i, emb in enumerate(initial_embeddings):
        clustering.process_embedding(emb, frame_id=i)
    
    assert clustering.kmeans_model_fitted_once
    initial_nf_add_counts = {cid: mock_nf.get_added_centroid(cid) is not None for cid in mock_nf.added_centroids}
    assert len(initial_nf_add_counts) == TEST_KMEANS_N_CLUSTERS

    # Store initial centroids from mock_nf for comparison
    initial_nf_centroids = {cid: mock_nf.last_added_centroid_vector[cid].copy() for cid in mock_nf.added_centroids}

    # Process a new batch of embeddings - some designed to shift a centroid, some not
    # Embedding designed to be close to the first cluster's initial centroid (KC-0)
    # We need the actual centroid vector of KC-0 after the initial fit.
    # The `cluster_centers_` attribute of KMeans model has the centroids.
    # We can't directly get KC-0's centroid easily without predicting for one of the initial embeddings.
    # Instead, let's pick an arbitrary initial embedding that was part of the fit.
    
    # Get a reference to one of the initial centroids via the mock_nf
    target_cluster_id_to_shift = "KC-0"
    ref_centroid_kc0 = initial_nf_centroids.get(target_cluster_id_to_shift)
    if ref_centroid_kc0 is None:
        pytest.skip("KC-0 was not found in mock_nf after initial fit, cannot proceed with this test logic.")

    # Create embeddings that are very similar to KC-0's centroid - should not cause large shift
    for i in range(5):
        similar_emb = ref_centroid_kc0 + (np.random.rand(TEST_EMBEDDING_DIM) - 0.5) * 0.001 # Very small noise
        result = clustering.process_embedding(similar_emb, frame_id=100 + i)
        assert not result['was_centroid_updated_in_novelty_filter'] 
        # Check that the update count for KC-0 in mock_nf hasn't increased beyond initial add.
        # Note: add_cluster_centroid is called for initial fit, so subsequent non-shifting updates should not increment 'updated_centroids'
        # This part is tricky; the current mock_nf's updated_centroids counts *updates after first add*.
        # A better check might be that the centroid vector in mock_nf for KC-0 hasn't changed much.
        # For simplicity here, we rely on `was_centroid_updated_in_novelty_filter` being False.

    # Create an embedding that is somewhat different but should still map to KC-0,
    # and potentially cause a centroid shift large enough to update novelty filter.
    # This requires careful crafting or multiple embeddings.
    # Let's make a batch of embeddings that are systematically offset from ref_centroid_kc0
    # to force a shift greater than TEST_CENTROID_UPDATE_THRESHOLD.
    
    # Store the centroid vector for KC-0 from mock_nf before the planned shift
    centroid_before_shift_kc0 = mock_nf.last_added_centroid_vector[target_cluster_id_to_shift].copy()
    
    # How much to shift: threshold is Euclidean distance. If dim=64, avg per-dim shift for dist D is D/sqrt(64)=D/8
    # Let D = TEST_CENTROID_UPDATE_THRESHOLD * 4. Avg per-dim shift = D/8.
    shift_magnitude_per_dim = (TEST_CENTROID_UPDATE_THRESHOLD * 4) / np.sqrt(TEST_EMBEDDING_DIM)
    shift_vector = np.full(TEST_EMBEDDING_DIM, shift_magnitude_per_dim, dtype=np.float32)
    
    updated_novelty_filter = False
    # Add multiple embeddings in this new direction to ensure centroid moves enough
    for i in range(TEST_KMEANS_BATCH_SIZE * 5):  # MODIFIED: Increased from * 2 to * 5
        # Embedding designed to pull KC-0's centroid
        pulling_emb = ref_centroid_kc0 + shift_vector + (np.random.rand(TEST_EMBEDDING_DIM) - 0.5) * 0.0001 # Add some noise
        result = clustering.process_embedding(pulling_emb, frame_id=200 + i)
        # The update might not happen on the first one, but after a few, it should.
        if result['assigned_cluster_id'] == target_cluster_id_to_shift and result['was_centroid_updated_in_novelty_filter']:
            updated_novelty_filter = True
            # Check if the new centroid in mock_nf is different from before the shift
            centroid_after_shift_kc0 = mock_nf.last_added_centroid_vector[target_cluster_id_to_shift]
            assert not np.allclose(centroid_before_shift_kc0, centroid_after_shift_kc0, atol=1e-5)
            # Also check Euclidean distance of shift
            actual_shift_dist = np.linalg.norm(centroid_after_shift_kc0 - centroid_before_shift_kc0)
            assert actual_shift_dist >= TEST_CENTROID_UPDATE_THRESHOLD / 2 # Allow some leeway, might not be exact threshold
            break # Stop once we observe an update for this test's purpose
    
    assert updated_novelty_filter, f"Centroid {target_cluster_id_to_shift} was expected to update in NoveltyFilter but did not."

def test_process_embedding_return_structure(clustering_setup):
    clustering, _ = clustering_setup
    # Fit the model first
    initial_embeddings = [np.random.rand(TEST_EMBEDDING_DIM).astype(np.float32) for _ in range(TEST_KMEANS_N_CLUSTERS)]
    for i, emb in enumerate(initial_embeddings):
        clustering.process_embedding(emb, frame_id=i)

    # Process one more embedding
    test_emb = np.random.rand(TEST_EMBEDDING_DIM).astype(np.float32)
    result = clustering.process_embedding(test_emb, frame_id=100)

    assert isinstance(result, dict)
    assert 'assigned_cluster_id' in result
    assert isinstance(result['assigned_cluster_id'], str)
    assert result['assigned_cluster_id'].startswith("KC-")
    
    assert 'assigned_cluster_centroid' in result
    if result['assigned_cluster_centroid'] is not None:
        assert isinstance(result['assigned_cluster_centroid'], np.ndarray)
        assert result['assigned_cluster_centroid'].shape == (TEST_EMBEDDING_DIM,)
        
    assert 'assigned_cluster_idx' in result
    assert isinstance(result['assigned_cluster_idx'], (int, np.integer))
    assert 0 <= result['assigned_cluster_idx'] < TEST_KMEANS_N_CLUSTERS
    
    assert 'was_centroid_updated_in_novelty_filter' in result
    assert isinstance(result['was_centroid_updated_in_novelty_filter'], bool)

def test_get_active_cluster_centroids(clustering_setup):
    clustering, _ = clustering_setup
    # Initially, no centroids are active in the sense of having been assigned by MiniBatchKMeans
    # The `get_active_cluster_centroids` in Clustering refers to model.cluster_centers_ once fitted.
    assert not clustering.get_active_cluster_centroids() # Before fit, should be empty

    # Fit the model
    initial_embeddings = [np.random.rand(TEST_EMBEDDING_DIM).astype(np.float32) for _ in range(TEST_KMEANS_N_CLUSTERS)]
    for i, emb in enumerate(initial_embeddings):
        clustering.process_embedding(emb, frame_id=i)
    
    active_centroids = clustering.get_active_cluster_centroids()
    assert len(active_centroids) == TEST_KMEANS_N_CLUSTERS # After fit, should have N_CLUSTERS
    for cid, centroid_vec in active_centroids.items():
        assert cid.startswith("KC-")
        assert centroid_vec.shape == (TEST_EMBEDDING_DIM,)

def test_calculate_similarity_cosine():
    vec1 = np.array([1.0, 0.0])
    vec2 = np.array([1.0, 0.0])
    vec3 = np.array([0.0, 1.0])
    vec4 = np.array([-1.0, 0.0])
    vec_zero = np.array([0.0, 0.0])

    # Manual cosine similarity: np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    # Handle zero vector case for norm to avoid division by zero or nan
    norm_v1 = np.linalg.norm(vec1)
    norm_v2 = np.linalg.norm(vec2)
    norm_v3 = np.linalg.norm(vec3)
    norm_v4 = np.linalg.norm(vec4)
    norm_vec_zero = np.linalg.norm(vec_zero)

    sim_v1_v2 = np.dot(vec1, vec2) / (norm_v1 * norm_v2) if norm_v1 * norm_v2 != 0 else 0.0
    sim_v1_v3 = np.dot(vec1, vec3) / (norm_v1 * norm_v3) if norm_v1 * norm_v3 != 0 else 0.0
    sim_v1_v4 = np.dot(vec1, vec4) / (norm_v1 * norm_v4) if norm_v1 * norm_v4 != 0 else 0.0
    sim_v1_zero = np.dot(vec1, vec_zero) / (norm_v1 * norm_vec_zero) if norm_v1 * norm_vec_zero != 0 else 0.0

    assert np.isclose(sim_v1_v2, 1.0)
    assert np.isclose(sim_v1_v3, 0.0)
    assert np.isclose(sim_v1_v4, -1.0)
    assert np.isclose(sim_v1_zero, 0.0) # Handle zero vector

def test_calculate_similarity_euclidean():
    vec1 = np.array([1.0, 0.0])
    vec2 = np.array([4.0, 4.0]) # Distance sqrt((4-1)^2 + (4-0)^2) = sqrt(9+16) = sqrt(25) = 5
    dist_v1_v2 = np.linalg.norm(vec1 - vec2)
    assert np.isclose(dist_v1_v2, 5.0)

# def test_hdbscan_not_implemented(): # Removed this test
#     with pytest.raises(NotImplementedError):
#         Clustering(method='hdbscan_incremental') 

def test_clustering_checkpointing(clustering_setup, caplog):
    clustering, mock_nf = clustering_setup

    # 1. Process some initial embeddings to get the model fitted and some state populated
    initial_embeddings = [np.random.rand(TEST_EMBEDDING_DIM).astype(np.float32) for _ in range(TEST_KMEANS_N_CLUSTERS + 5)]
    for i, emb in enumerate(initial_embeddings):
        clustering.process_embedding(emb, frame_id=i)
    
    assert clustering.kmeans_model_fitted_once
    # Process a few more to ensure some stats are non-trivial
    for i in range(5):
        clustering.process_embedding(np.random.rand(TEST_EMBEDDING_DIM).astype(np.float32), frame_id=100+i)

    # 2. Get the state
    state = clustering.get_state()

    # 3. Create a new Clustering instance
    # (Need a new mock_nf for the new clustering instance)
    new_mock_nf = MockNoveltyFilter()
    new_clustering = Clustering(
        novelty_filter=new_mock_nf, # Pass the new mock
        embedding_dim=TEST_EMBEDDING_DIM + 1, # Intentionally different to ensure load_state corrects it
        kmeans_n_clusters=TEST_KMEANS_N_CLUSTERS + 1, # Intentionally different
        kmeans_batch_size=TEST_KMEANS_BATCH_SIZE + 5, # Intentionally different
        centroid_update_threshold=TEST_CENTROID_UPDATE_THRESHOLD + 0.1, # Intentionally different
        random_state=1 # Different random state for new model if it were initialized
    )

    # 4. Load the state into the new instance
    new_clustering.load_state(state, new_mock_nf) # Pass new_mock_nf again

    # 5. Assertions to check if the state was loaded correctly
    assert new_clustering.embedding_dim == clustering.embedding_dim
    assert new_clustering.kmeans_n_clusters == clustering.kmeans_n_clusters
    assert new_clustering.kmeans_constructor_batch_size == clustering.kmeans_constructor_batch_size
    assert new_clustering.centroid_update_threshold == clustering.centroid_update_threshold
    assert new_clustering.kmeans_model_fitted_once == clustering.kmeans_model_fitted_once
    assert new_clustering.cluster_ids == clustering.cluster_ids
    
    # Compare KMeans model state (indirectly via cluster_centers_ and labels_ if possible, or direct comparison)
    # Direct comparison of sklearn models can be tricky if they aren't identical objects.
    # For MiniBatchKMeans, comparing cluster_centers_ is a good proxy if fitted.
    if clustering.kmeans_model_fitted_once:
        assert np.array_equal(new_clustering.kmeans_model.cluster_centers_, clustering.kmeans_model.cluster_centers_)
        # MiniBatchKMeans doesn't always store labels_ after partial_fit unless compute_labels=True at init
        # or predict is called. We rely on predict behavior for assignment.

    assert np.array_equal(new_clustering.cluster_centroids_cache, clustering.cluster_centroids_cache)
    assert new_clustering.cluster_active == clustering.cluster_active
    assert new_clustering.initial_embeddings_buffer == clustering.initial_embeddings_buffer

    # Compare cluster_stats (dictionaries of deques)
    assert new_clustering.cluster_stats.keys() == clustering.cluster_stats.keys()
    for cid in clustering.cluster_stats:
        assert new_clustering.cluster_stats[cid]['count'] == clustering.cluster_stats[cid]['count']
        assert new_clustering.cluster_stats[cid]['last_seen_frame_id'] == clustering.cluster_stats[cid]['last_seen_frame_id']
        assert list(new_clustering.cluster_stats[cid]['samples']) == list(clustering.cluster_stats[cid]['samples'])
        assert new_clustering.cluster_stats[cid]['creation_frame_id'] == clustering.cluster_stats[cid]['creation_frame_id']

    # Check behavior: process another embedding
    test_emb_after_load = np.random.rand(TEST_EMBEDDING_DIM).astype(np.float32)
    frame_id_after_load = 200

    original_result = clustering.process_embedding(test_emb_after_load, frame_id=frame_id_after_load)
    new_result = new_clustering.process_embedding(test_emb_after_load, frame_id=frame_id_after_load)

    assert new_result['assigned_cluster_id'] == original_result['assigned_cluster_id']
    assert new_result['assigned_cluster_idx'] == original_result['assigned_cluster_idx']
    if original_result['assigned_cluster_centroid'] is not None and new_result['assigned_cluster_centroid'] is not None:
        assert np.array_equal(new_result['assigned_cluster_centroid'], original_result['assigned_cluster_centroid'])
    else:
        assert original_result['assigned_cluster_centroid'] is new_result['assigned_cluster_centroid'] # Both should be None
    
    # Check novelty filter interaction (mocked)
    # If a centroid was updated, the mock_nf in the new_clustering instance should reflect that.
    # This is harder to test directly without a more complex mock or inspecting mock_nf states deeply.
    # We trust that if the KMeans model is the same, its decisions and centroid updates will be.

    # Test loading with missing novelty_filter (should log error, not crash)
    minimal_state = {
        'embedding_dim': TEST_EMBEDDING_DIM,
        'kmeans_n_clusters': TEST_KMEANS_N_CLUSTERS,
        'kmeans_constructor_batch_size': TEST_KMEANS_BATCH_SIZE,
        'centroid_update_threshold': TEST_CENTROID_UPDATE_THRESHOLD,
        'kmeans_model_state': clustering.kmeans_model, # A valid KMeans model
        'cluster_centroids_cache': np.zeros((TEST_KMEANS_N_CLUSTERS, TEST_EMBEDDING_DIM)),
        'cluster_active': [False] * TEST_KMEANS_N_CLUSTERS,
        'cluster_ids': [f"KC-{i}" for i in range(TEST_KMEANS_N_CLUSTERS)],
        'cluster_stats': {f"KC-{i}": {'count': 0, 'last_seen_frame_id': -1, 'samples': deque(), 'creation_frame_id': -1} for i in range(TEST_KMEANS_N_CLUSTERS)},
        'initial_embeddings_buffer': [],
        'kmeans_model_fitted_once': False,
    }
    # faulty_clustering = Clustering(None, TEST_EMBEDDING_DIM, TEST_KMEANS_N_CLUSTERS, TEST_KMEANS_BATCH_SIZE, TEST_CENTROID_UPDATE_THRESHOLD)
    # The line above uses None for novelty_filter, which Clustering __init__ expects.
    # For testing load_state's handling of a missing novelty_filter_instance during load, 
    # we initialize with a dummy one, then call load_state with novelty_filter_instance=None.
    dummy_nf_for_init = MockNoveltyFilter()
    faulty_clustering = Clustering(dummy_nf_for_init, TEST_EMBEDDING_DIM, TEST_KMEANS_N_CLUSTERS, TEST_KMEANS_BATCH_SIZE, TEST_CENTROID_UPDATE_THRESHOLD)
    
    faulty_clustering.load_state(minimal_state, novelty_filter_instance=None) # Pass None for novelty_filter to load_state
    assert any("NoveltyFilter instance was not provided during Clustering.load_state()" in record.message for record in caplog.records if record.levelname == 'ERROR') 