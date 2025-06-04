import pytest
import numpy as np
import os
import json
from unittest.mock import MagicMock, patch, mock_open
from collections import deque
import time
import datetime # Added for SliceManifestMetadata in new tests
import logging # ADDED import

from slice_finder.slice_lifecycle_manager import SliceLifecycleManager
# Clustering and NoveltyFilter imports are not needed if the old tests using them are removed
# from slice_finder.clustering import Clustering 
# from slice_finder.novelty_filter import NoveltyFilter
from slice_finder.data_structures import FrameData, SliceManifest, SliceManifestMetadata, SliceManifestSamples # Updated imports

# Default config for tests (this one seems to be for the older SLM tests, will be removed)
# @pytest.fixture
# def test_config():
#     return {
#         'novelty_threshold': 0.6,      
#         'merge_threshold': 0.95,       
#         'min_slice_size': 3,          
#         'purity_threshold': 0.90,      
#         'idle_threshold': 50,          
#         'manifest_revision_delta_percent': 10.0,
#         'output_manifest_dir': 'tests/output_test_slices',
#         'merge_check_interval_frames': 5, 
#         'idle_check_interval_frames': 10, 
#         'default_schema_version': 4,
#         'embedding_dim': 4 
#     }

# mock_clustering, mock_novelty_filter, and the first lifecycle_manager fixture 
# are for an older version/style of SLM tests. Commenting them out.

# @pytest.fixture
# def mock_clustering(test_config):
#     # ... (implementation of old mock_clustering)
#     clustering = MagicMock()
#     clustering.clusters = {}
#     clustering._next_cluster_idx_internal = 0 
#     clustering.delete_cluster = MagicMock(return_value=True)
#     def get_next_id_str(internal_id):
#         return f"C-{internal_id}"
#     def _create_new_cluster_mock(embedding, frame_id):
#         new_id_num = clustering._next_cluster_idx_internal
#         new_id_str = get_next_id_str(new_id_num)
#         clustering._next_cluster_idx_internal += 1
#         clustering.clusters[new_id_str] = {
#             'centroid': embedding.copy(),'count': 1,
#             'last_seen_frame_id': frame_id, 'creation_frame_id': frame_id,
#             'purity': 1.0, 'schema_version': test_config['default_schema_version'],
#             'samples': deque([frame_id], maxlen=2000) 
#         }
#         return new_id_str
#     def _add_embedding_mock(cluster_id_str, embedding, frame_id):
#         if cluster_id_str in clustering.clusters:
#             info = clustering.clusters[cluster_id_str]
#             info['centroid'] = (info['centroid'] * info['count'] + embedding) / (info['count'] + 1)
#             info['count'] += 1
#             info['last_seen_frame_id'] = frame_id
#             info['samples'].append(frame_id)
#         else:
#             _create_new_cluster_mock(embedding, frame_id) 
#     clustering.create_new_cluster = MagicMock(side_effect=_create_new_cluster_mock)
#     clustering.add_embedding_to_cluster = MagicMock(side_effect=_add_embedding_mock)
#     clustering.get_cluster_info = MagicMock(side_effect=lambda cid: clustering.clusters.get(cid))
#     clustering.calculate_similarity = MagicMock(side_effect=lambda e1, e2: np.dot(e1,e2) / (np.linalg.norm(e1)*np.linalg.norm(e2) + 1e-9))
#     return clustering


# @pytest.fixture
# def mock_novelty_filter(test_config):
#     novelty_filter = MagicMock(spec=NoveltyFilter)
#     novelty_filter.threshold = test_config['novelty_threshold']
#     novelty_filter.known_centroids_mock = {} 
#     def _add_representation_mock(cluster_id_str, embedding):
#         novelty_filter.known_centroids_mock[cluster_id_str] = embedding.copy()
#     def _check_novelty_mock(embedding):
#         if not novelty_filter.known_centroids_mock:
#             return True, None
#         min_dist = float('inf')
#         nearest_cid = None
#         for cid, centroid_emb in novelty_filter.known_centroids_mock.items():
#             dist = np.linalg.norm(embedding - centroid_emb) 
#             if dist < min_dist:
#                 min_dist = dist
#                 nearest_cid = cid
#         is_novel = min_dist > novelty_filter.threshold
#         return is_novel, (None if is_novel else nearest_cid)
#     novelty_filter.add_cluster_representation = MagicMock(side_effect=_add_representation_mock)
#     novelty_filter.check_novelty = MagicMock(side_effect=_check_novelty_mock)
#     return novelty_filter

# @pytest.fixture
# def lifecycle_manager(mock_clustering, mock_novelty_filter, test_config): # This fixture caused TypeError
#     output_dir = test_config['output_manifest_dir']
#     if os.path.exists(output_dir):
#         for f in os.listdir(output_dir):
#             os.remove(os.path.join(output_dir, f))
#     else:
#         os.makedirs(output_dir, exist_ok=True)
#     # manager = SliceLifecycleManager(mock_clustering, mock_novelty_filter, test_config) # Incorrect call
#     # For the purpose of commenting out, we don't need to return anything valid here
#     pass


# Test process_embedding: new cluster creation (OLD - COMMENTED OUT)
# def test_process_embedding_novel_creates_cluster(lifecycle_manager, mock_clustering, mock_novelty_filter, test_config):
#     pass

# Test process_embedding: assign to existing cluster (OLD - COMMENTED OUT)
# def test_process_embedding_existing_assigns_cluster(lifecycle_manager, mock_clustering, mock_novelty_filter):
#     pass

# @patch('json.dump')
# @patch('builtins.open', new_callable=mock_open)
# def test_manifest_emission_on_readiness(mock_file_open, mock_json_dump, lifecycle_manager, mock_clustering, mock_novelty_filter, test_config):
#     pass

# @patch('json.dump')
# @patch('builtins.open', new_callable=mock_open)
# def test_merge_slices(mock_file, mock_json_dump, lifecycle_manager, mock_clustering, mock_novelty_filter, test_config):
#     pass

# def test_idle_cluster_pruning(lifecycle_manager, mock_clustering, mock_novelty_filter, test_config):
#     pass

# TODO: Add test for F-7 (manifest revision on significant membership change)
# TODO: Add test for _generate_slice_id format if it were more complex

# --- Start of the newer SLM tests that use config-based initialization --- 
TEST_EMBEDDING_DIM = 64 

@pytest.fixture
def default_slm_config():
    output_dir = 'tests/output_test_slices/slm_tests'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    else: 
        for f in os.listdir(output_dir):
            os.remove(os.path.join(output_dir, f))

    return {
        'min_slice_size': 5,            
        'manifest_schema_version': 4, 
        'train_val_split_ratio': 0.6,
        'slice_id_prefix': "S-",
        # 'output_manifest_dir': output_dir, 
        'max_samples_per_candidate_factor': 1.5 
    }

@pytest.fixture
def slm_manager(default_slm_config): 
    manager = SliceLifecycleManager(config=default_slm_config)
    return manager

def create_test_frame_data(frame_id_val, cluster_id_val, timestamp_val=None) -> FrameData:
    return FrameData(
        frame_id=str(frame_id_val),
        timestamp=timestamp_val if timestamp_val is not None else time.time(),
        embedding=np.random.rand(TEST_EMBEDDING_DIM).astype(np.float32),
        is_novel=False, 
        assigned_cluster_id=cluster_id_val,
        png_bytes=b"dummy_png_bytes"
    )

def test_slm_initialization(slm_manager, default_slm_config):
    assert slm_manager.m_min == default_slm_config['min_slice_size']
    assert slm_manager.default_schema_version == default_slm_config['manifest_schema_version']
    assert isinstance(slm_manager.active_slice_candidates, dict)
    assert isinstance(slm_manager.ready_manifests_queue, deque) 
    assert slm_manager.next_slice_id_num == 0

def test_process_frame_new_candidate_creation(slm_manager, default_slm_config): # Added default_slm_config
    frame_data_kc0 = create_test_frame_data(frame_id_val="f1", cluster_id_val="KC-0")
    
    slm_manager.process_frame_info( 
        frame_id=1, # SLM expects int frame_id
        timestamp=frame_data_kc0.timestamp, 
        embedding=frame_data_kc0.embedding, 
        assigned_kmeans_cluster_id=frame_data_kc0.assigned_cluster_id,
        is_novel_vs_kmeans=frame_data_kc0.is_novel, 
        distance_to_nearest_kmeans_centroid=0.1 
    )
    manifests = slm_manager.get_ready_manifests()
    assert not manifests 

    assert "KC-0" in slm_manager.active_slice_candidates
    candidate_kc0 = slm_manager.active_slice_candidates["KC-0"]
    assert candidate_kc0['kmeans_cluster_id'] == "KC-0" 
    assert candidate_kc0['unique_slice_id'].startswith("S-")
    assert len(candidate_kc0['frame_samples']) == 1 
    sample_in_buffer_frame_id = candidate_kc0['frame_samples'][0] 
    assert sample_in_buffer_frame_id == 1 
    assert candidate_kc0['creation_frame_id'] == 1 
    assert candidate_kc0['creation_timestamp'] == frame_data_kc0.timestamp 

def test_process_frame_adds_to_existing_candidate(slm_manager):
    frame_data1_kc0 = create_test_frame_data(frame_id_val="f10", cluster_id_val="KC-0", timestamp_val=100.0)
    slm_manager.process_frame_info( 
        frame_id=10, timestamp=frame_data1_kc0.timestamp, embedding=frame_data1_kc0.embedding,
        assigned_kmeans_cluster_id=frame_data1_kc0.assigned_cluster_id, is_novel_vs_kmeans=False, distance_to_nearest_kmeans_centroid=0.1
    )
    
    frame_data2_kc0 = create_test_frame_data(frame_id_val="f11", cluster_id_val="KC-0", timestamp_val=101.0)
    slm_manager.process_frame_info(
        frame_id=11, timestamp=frame_data2_kc0.timestamp, embedding=frame_data2_kc0.embedding,
        assigned_kmeans_cluster_id=frame_data2_kc0.assigned_cluster_id, is_novel_vs_kmeans=False, distance_to_nearest_kmeans_centroid=0.1
    )
    manifests = slm_manager.get_ready_manifests()
    assert not manifests

    candidate_kc0 = slm_manager.active_slice_candidates["KC-0"]
    assert len(candidate_kc0['frame_samples']) == 2
    assert candidate_kc0['frame_samples'][0] == 10
    assert candidate_kc0['frame_samples'][1] == 11
    assert candidate_kc0['creation_frame_id'] == 10 

    frame_data1_kc1 = create_test_frame_data(frame_id_val="f20", cluster_id_val="KC-1", timestamp_val=200.0)
    slm_manager.process_frame_info(
        frame_id=20, timestamp=frame_data1_kc1.timestamp, embedding=frame_data1_kc1.embedding,
        assigned_kmeans_cluster_id=frame_data1_kc1.assigned_cluster_id, is_novel_vs_kmeans=True, distance_to_nearest_kmeans_centroid=0.8
    )
    assert "KC-1" in slm_manager.active_slice_candidates
    candidate_kc1 = slm_manager.active_slice_candidates["KC-1"]
    assert len(candidate_kc1['frame_samples']) == 1
    assert candidate_kc0['creation_frame_id'] == 10 

def test_manifest_emission_when_ready(slm_manager, default_slm_config):
    cluster_id = "KC-TestEmit"
    min_size = default_slm_config['min_slice_size'] 

    for i in range(min_size - 1):
        # frame_data = create_test_frame_data(frame_id_val=f"f_emit_{i}", cluster_id_val=cluster_id, timestamp_val=300.0+i)
        slm_manager.process_frame_info(
            frame_id=i, timestamp=300.0+i, embedding=np.random.rand(TEST_EMBEDDING_DIM).astype(np.float32), # Simplified
            assigned_kmeans_cluster_id=cluster_id, 
            is_novel_vs_kmeans= (i==0), 
            distance_to_nearest_kmeans_centroid=0.1
        )
        manifests = slm_manager.get_ready_manifests()
        assert not manifests
        assert len(slm_manager.ready_manifests_queue) == 0

    # final_frame_data = create_test_frame_data(frame_id_val=f"f_emit_{min_size-1}", cluster_id_val=cluster_id, timestamp_val=300.0+min_size-1)
    slm_manager.process_frame_info(
        frame_id=min_size-1, timestamp=300.0+min_size-1, embedding=np.random.rand(TEST_EMBEDDING_DIM).astype(np.float32), # Simplified
        assigned_kmeans_cluster_id=cluster_id, 
        is_novel_vs_kmeans=False, 
        distance_to_nearest_kmeans_centroid=0.1
    )
    
    emitted_manifests_list = slm_manager.get_ready_manifests()
    assert len(emitted_manifests_list) == 1
    emitted_manifest_dict = emitted_manifests_list[0]
    
    assert isinstance(emitted_manifest_dict, dict)
    assert len(slm_manager.ready_manifests_queue) == 0 

    assert emitted_manifest_dict['slice_id'].startswith("S-")
    assert emitted_manifest_dict['slice_metadata']['kmeans_cluster_id'] == cluster_id
    assert emitted_manifest_dict['schema_version'] == default_slm_config['manifest_schema_version']
    assert emitted_manifest_dict['slice_metadata']['slice_creation_frame_id'] == 0 
    assert emitted_manifest_dict['slice_metadata']['first_sample_frame_id_in_manifest'] == 0 
    assert emitted_manifest_dict['slice_metadata']['manifest_emission_frame_id'] == min_size -1
    assert emitted_manifest_dict['slice_metadata']['manifest_emission_timestamp'] == 300.0 + min_size - 1
    assert emitted_manifest_dict['parent_slice_id'] is None
    assert emitted_manifest_dict['hyperparameters'] is not None 

    total_samples_in_manifest = len(emitted_manifest_dict['samples_train']) + len(emitted_manifest_dict['samples_validation'])
    assert total_samples_in_manifest == min_size 
    
    expected_train_count = int(min_size * default_slm_config['train_val_split_ratio'])
    expected_val_count = min_size - expected_train_count
    assert len(emitted_manifest_dict['samples_train']) == expected_train_count
    assert len(emitted_manifest_dict['samples_validation']) == expected_val_count

    original_frame_ids = {i for i in range(min_size)} 
    manifest_frame_ids = set(emitted_manifest_dict['samples_train']) | set(emitted_manifest_dict['samples_validation'])
    assert original_frame_ids == manifest_frame_ids

    assert not (set(emitted_manifest_dict['samples_train']) & set(emitted_manifest_dict['samples_validation']))

    candidate = slm_manager.active_slice_candidates[cluster_id]
    assert candidate['manifest_emitted'] is True
    assert candidate['manifest_emission_frame_id'] == min_size -1 


def test_manifest_re_emission_logic_placeholder(slm_manager, default_slm_config):
    cluster_id = "KC-ReEmit"
    min_size = default_slm_config['min_slice_size'] 

    for i in range(min_size):
        # frame_data = create_test_frame_data(f"f_re_{i}", cluster_id, 400.0+i)
        slm_manager.process_frame_info(
            frame_id=i, timestamp=400.0+i, embedding=np.random.rand(TEST_EMBEDDING_DIM).astype(np.float32),
            assigned_kmeans_cluster_id=cluster_id, 
            is_novel_vs_kmeans=(i==0), distance_to_nearest_kmeans_centroid=0.1)
    
    first_manifests = slm_manager.get_ready_manifests()
    assert len(first_manifests) == 1
    assert slm_manager.active_slice_candidates[cluster_id]['manifest_emitted'] is True

    # frame_data_extra = create_test_frame_data(f"f_re_{min_size}", cluster_id, 400.0+min_size)
    slm_manager.process_frame_info(
        frame_id=min_size, timestamp=400.0+min_size, embedding=np.random.rand(TEST_EMBEDDING_DIM).astype(np.float32),
        assigned_kmeans_cluster_id=cluster_id, 
        is_novel_vs_kmeans=False, distance_to_nearest_kmeans_centroid=0.1)

    second_manifests = slm_manager.get_ready_manifests()
    assert not second_manifests 
    
    assert slm_manager.active_slice_candidates[cluster_id]['manifest_emitted'] is True 
    assert slm_manager.active_slice_candidates[cluster_id]['current_sample_count'] == min_size # MODIFIED: Count stops after emission

def test_log_emitted_manifest_summary(slm_manager, default_slm_config, caplog):
    cluster_id1 = "KC_LogSum_1"
    cluster_id2 = "KC_LogSum_2"
    min_size = default_slm_config['min_slice_size']

    for i in range(min_size):
        slm_manager.process_frame_info(frame_id=i, timestamp=time.time(), embedding=np.array([0.1]*TEST_EMBEDDING_DIM, dtype=np.float32), assigned_kmeans_cluster_id=cluster_id1, is_novel_vs_kmeans=(i==0),distance_to_nearest_kmeans_centroid=0.1)
    
    for i in range(min_size):
        slm_manager.process_frame_info(frame_id=min_size+i, timestamp=time.time(), embedding=np.array([0.2]*TEST_EMBEDDING_DIM, dtype=np.float32), assigned_kmeans_cluster_id=cluster_id2, is_novel_vs_kmeans=(i==0),distance_to_nearest_kmeans_centroid=0.1)

    all_manifests_emitted = slm_manager.get_ready_manifests() 
    assert len(all_manifests_emitted) == 2 

    first_manifest_id = all_manifests_emitted[0]['slice_id']
    second_manifest_id = all_manifests_emitted[1]['slice_id']

    caplog.set_level(logging.INFO) # ADDED: Set log level for caplog
    slm_manager.log_emitted_manifest_summary()
    # captured = capsys.readouterr() # REMOVED

    assert "--- Summary of Emitted Slice Manifests ---" in caplog.text # MODIFIED
    assert f"Slice ID: {first_manifest_id}" in caplog.text # MODIFIED
    assert f"(from KC: {cluster_id1})" in caplog.text # MODIFIED
    assert f"Slice ID: {second_manifest_id}" in caplog.text # MODIFIED
    assert f"(from KC: {cluster_id2})" in caplog.text # MODIFIED
    assert "(Found 2 manifests with 'manifest_emitted'=True)" in caplog.text # MODIFIED