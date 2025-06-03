import pytest
import numpy as np
from collections import deque
from slice_finder.clustering import Clustering

@pytest.fixture
def clustering_manager():
    """Provides a Clustering instance for tests."""
    return Clustering(embedding_dim=4) # Simple embedding dim for tests

def test_clustering_initialization(clustering_manager):
    assert clustering_manager.method == 'minibatch_kmeans'
    assert clustering_manager.embedding_dim == 4
    assert len(clustering_manager.clusters) == 0
    assert clustering_manager.next_cluster_idx == 0

def test_create_new_cluster(clustering_manager):
    emb1 = np.array([0.1, 0.2, 0.3, 0.4])
    frame_id1 = 100
    cluster_id1_str = clustering_manager.create_new_cluster(emb1, frame_id1)

    assert cluster_id1_str == "C-0"
    assert cluster_id1_str in clustering_manager.clusters
    cluster_info1 = clustering_manager.get_cluster_info(cluster_id1_str)
    assert cluster_info1 is not None
    assert np.array_equal(cluster_info1['centroid'], emb1)
    assert cluster_info1['count'] == 1
    assert cluster_info1['last_seen_frame_id'] == frame_id1
    assert cluster_info1['purity'] == 1.0
    assert cluster_info1['creation_frame_id'] == frame_id1
    assert cluster_info1['samples'] == deque([frame_id1], maxlen=2000)

    emb2 = np.array([0.5, 0.6, 0.7, 0.8])
    frame_id2 = 101
    cluster_id2_str = clustering_manager.create_new_cluster(emb2, frame_id2)
    assert cluster_id2_str == "C-1"
    assert len(clustering_manager.clusters) == 2

def test_add_embedding_to_cluster(clustering_manager):
    emb1 = np.array([1.0, 0.0, 0.0, 0.0])
    frame_id1 = 1
    cluster_id_str = clustering_manager.create_new_cluster(emb1, frame_id1)

    emb2 = np.array([0.8, 0.2, 0.0, 0.0]) # Similar to emb1
    frame_id2 = 2
    clustering_manager.add_embedding_to_cluster(cluster_id_str, emb2, frame_id2)

    cluster_info = clustering_manager.get_cluster_info(cluster_id_str)
    assert cluster_info['count'] == 2
    assert cluster_info['last_seen_frame_id'] == frame_id2
    assert list(cluster_info['samples']) == [frame_id1, frame_id2]
    # Check centroid update: (emb1*1 + emb2*1) / 2
    expected_centroid = (emb1 + emb2) / 2.0
    assert np.allclose(cluster_info['centroid'], expected_centroid)

    # Add another embedding
    emb3 = np.array([0.9, 0.1, 0.0, 0.0])
    frame_id3 = 3
    clustering_manager.add_embedding_to_cluster(cluster_id_str, emb3, frame_id3)
    cluster_info = clustering_manager.get_cluster_info(cluster_id_str)
    assert cluster_info['count'] == 3
    # Check centroid update: (expected_centroid*2 + emb3*1) / 3
    expected_centroid_2 = (expected_centroid * 2 + emb3) / 3.0
    assert np.allclose(cluster_info['centroid'], expected_centroid_2)

def test_add_embedding_to_unknown_cluster(clustering_manager, capsys):
    emb = np.array([0.1,0.1,0.1,0.1])
    clustering_manager.add_embedding_to_cluster("C-999", emb, 1)
    captured = capsys.readouterr()
    assert "Warning: Cluster C-999 not found" in captured.out

def test_get_all_centroids(clustering_manager):
    emb1 = np.array([0.1, 0.2, 0.3, 0.4])
    emb2 = np.array([0.5, 0.6, 0.7, 0.8])
    cid1 = clustering_manager.create_new_cluster(emb1, 1)
    cid2 = clustering_manager.create_new_cluster(emb2, 2)

    centroids = clustering_manager.get_all_centroids()
    assert len(centroids) == 2
    assert np.array_equal(centroids[cid1], emb1)
    assert np.array_equal(centroids[cid2], emb2)

def test_calculate_similarity_cosine():
    cm = Clustering(embedding_dim=2) # Instance just to use the method
    vec1 = np.array([1.0, 0.0])
    vec2 = np.array([1.0, 0.0])
    vec3 = np.array([0.0, 1.0])
    vec4 = np.array([-1.0, 0.0])
    vec_zero = np.array([0.0, 0.0])

    assert np.isclose(cm.calculate_similarity(vec1, vec2, metric='cosine'), 1.0)
    assert np.isclose(cm.calculate_similarity(vec1, vec3, metric='cosine'), 0.0)
    assert np.isclose(cm.calculate_similarity(vec1, vec4, metric='cosine'), -1.0)
    assert np.isclose(cm.calculate_similarity(vec1, vec_zero, metric='cosine'), 0.0) # Handle zero vector

def test_calculate_similarity_euclidean():
    cm = Clustering(embedding_dim=2)
    vec1 = np.array([1.0, 0.0])
    vec2 = np.array([4.0, 4.0]) # Distance sqrt((4-1)^2 + (4-0)^2) = sqrt(9+16) = sqrt(25) = 5
    assert np.isclose(cm.calculate_similarity(vec1, vec2, metric='euclidean'), 5.0)

def test_calculate_similarity_unsupported(clustering_manager):
    emb1 = np.array([1.0, 0.0])
    emb2 = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match="Unsupported similarity metric: unsupported_metric"):
        clustering_manager.calculate_similarity(emb1, emb2, metric='unsupported_metric')

def test_hdbscan_not_implemented():
    with pytest.raises(NotImplementedError):
        Clustering(method='hdbscan_incremental') 