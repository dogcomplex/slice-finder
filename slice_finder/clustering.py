import numpy as np
from sklearn.cluster import MiniBatchKMeans
# import hdbscan # For Option B
from collections import defaultdict, deque
import time
import logging

logger = logging.getLogger(__name__)

class Clustering:
    def __init__(self, 
                 novelty_filter, 
                 embedding_dim: int,
                 kmeans_n_clusters: int, 
                 kmeans_batch_size: int, # For MiniBatchKMeans constructor
                 centroid_update_threshold: float = 0.01,
                 random_state: int = 0): # For reproducibility
        """
        Initializes the Clustering component using MiniBatchKMeans.

        Args:
            novelty_filter: An instance of the NoveltyFilter class.
            embedding_dim (int): Dimensionality of the input embeddings.
            kmeans_n_clusters (int): Number of clusters for MiniBatchKMeans.
            kmeans_batch_size (int): Batch size for the MiniBatchKMeans constructor.
                                     This influences its internal processing during partial_fit.
            centroid_update_threshold (float): If a centroid's Euclidean distance changes by more 
                                               than this, NoveltyFilter is updated.
            random_state (int): Random state for MiniBatchKMeans for reproducibility.
        """
        self.novelty_filter = novelty_filter
        self.embedding_dim = embedding_dim
        self.kmeans_n_clusters = kmeans_n_clusters
        self.kmeans_constructor_batch_size = kmeans_batch_size
        self.centroid_update_threshold = centroid_update_threshold

        # Initialize MiniBatchKMeans
        # n_init='auto' is available in scikit-learn >= 1.3, might need adjustment for older versions.
        # For simplicity and compatibility, we might stick to default n_init=3 or specify an int.
        # Using compute_labels=False as we predict explicitly.
        try:
            self.kmeans_model = MiniBatchKMeans(
                n_clusters=self.kmeans_n_clusters,
                batch_size=self.kmeans_constructor_batch_size,
                random_state=random_state,
                n_init='auto', # Recommended for scikit-learn >= 1.3
                compute_labels=False, # We call predict explicitly
                max_no_improvement=10 # Default, to stop if batches don't improve
            )
        except TypeError: # Fallback for older scikit-learn without n_init='auto'
             logger.warning("MiniBatchKMeans n_init='auto' not supported (requires scikit-learn >= 1.3). Falling back to n_init=3.")
             self.kmeans_model = MiniBatchKMeans(
                n_clusters=self.kmeans_n_clusters,
                batch_size=self.kmeans_constructor_batch_size,
                random_state=random_state,
                n_init=3, 
                compute_labels=False,
                max_no_improvement=10
            )


        # Cache for current centroids to detect changes
        self.cluster_centroids_cache = np.zeros((self.kmeans_n_clusters, self.embedding_dim))
        
        # Track if a cluster has received any points
        self.cluster_active = [False] * self.kmeans_n_clusters
        
        # Stable string IDs for KMeans clusters (e.g., "KC-0", "KC-1")
        self.cluster_ids = [f"KC-{i}" for i in range(self.kmeans_n_clusters)]
        
        # Statistics for each KMeans cluster
        # Maxlen for samples deque can be configured if needed, e.g., from M_min
        self.cluster_stats = {
            cid: {'count': 0, 
                  'last_seen_frame_id': -1, 
                  'samples': deque(maxlen=2000), # Default M_min, can be configured
                  'creation_frame_id': -1 
                 } for cid in self.cluster_ids
        }
        
        # For initial batch accumulation
        self.initial_embeddings_buffer = []
        self.kmeans_model_fitted_once = False # Flag to indicate if initial .fit() has been called

        logger.info(f"Clustering (MiniBatchKMeans) initialized with {self.kmeans_n_clusters} clusters.")
        logger.info(f"  Embedding Dimension: {self.embedding_dim}")
        logger.info(f"  KMeans Batch Size (constructor): {self.kmeans_constructor_batch_size}")
        logger.info(f"  Centroid Update Threshold for NoveltyFilter: {self.centroid_update_threshold}")
        logger.info(f"  Will buffer initial {self.kmeans_n_clusters} embeddings for first .fit() call.")

    def _update_novelty_filter_and_cache(self, kmeans_idx: int, current_centroid: np.ndarray, reason: str = "change"):
        cluster_id_to_update = self.cluster_ids[kmeans_idx]
        self.novelty_filter.add_cluster_centroid(cluster_id_to_update, current_centroid)
        self.cluster_centroids_cache[kmeans_idx] = current_centroid.copy()
        logger.debug(f"NoveltyFilter updated for KMeans cluster {cluster_id_to_update} (idx {kmeans_idx}) due to {reason}. Centroid: {current_centroid[:3]}...")

    def process_embedding(self, embedding: np.ndarray, frame_id: int) -> dict:
        """
        Processes a single embedding: fits to MiniBatchKMeans, updates centroids in NoveltyFilter if changed.

        Args:
            embedding (np.ndarray): The input embedding (1D).
            frame_id (int): The ID of the frame this embedding belongs to.

        Returns:
            dict: 
                - assigned_cluster_id: The string ID of the KMeans cluster the embedding was assigned to.
                - assigned_centroid: The centroid vector of the assigned KMeans cluster.
                - assigned_kmeans_idx: The numeric index of the assigned KMeans cluster.
                - was_centroid_updated_in_novelty_filter: Boolean indicating if the centroid was updated in the NoveltyFilter.
        """
        # Initialize return flag for centroid update
        was_centroid_updated_in_novelty_filter_this_call = False

        if embedding.ndim == 1:
            flat_embedding = embedding.reshape(1, -1).astype(np.float64)
        elif embedding.ndim == 2 and embedding.shape[0] == 1:
            flat_embedding = embedding.astype(np.float64)
        else:
            logger.error(f"Invalid embedding shape: {embedding.shape}. Expected 1D or (1, D).")
            return {
                'assigned_cluster_id': "KC_ERROR_SHAPE", 
                'assigned_cluster_centroid': None, 
                'assigned_cluster_idx': -1,
                'was_centroid_updated_in_novelty_filter': False
            }

        if not self.kmeans_model_fitted_once:
            self.initial_embeddings_buffer.append(embedding) # Store 1D embedding
            logger.debug(f"Frame {frame_id}: Buffering embedding. Buffer size: {len(self.initial_embeddings_buffer)}/{self.kmeans_n_clusters}")

            if len(self.initial_embeddings_buffer) >= self.kmeans_n_clusters:
                initial_embeddings_np = np.array(self.initial_embeddings_buffer, dtype=np.float64)
                logger.info(f"Buffer full. Performing initial .fit() on KMeans model with {initial_embeddings_np.shape[0]} embeddings.")
                try:
                    self.kmeans_model.fit(initial_embeddings_np)
                except ValueError as e:
                     logger.error(f"ValueError during initial KMeans .fit(): {e}. This might happen if k_means_n_clusters is too high for very similar initial samples.")
                     # We can't proceed if fit fails.
                     return {
                         'assigned_cluster_id': "KC_ERROR_FIT", 
                         'assigned_cluster_centroid': None, 
                         'assigned_cluster_idx': -1,
                         'was_centroid_updated_in_novelty_filter': False
                     }

                self.kmeans_model_fitted_once = True
                self.initial_embeddings_buffer.clear()
                logger.info("Initial KMeans .fit() complete. Model is now active.")

                # After first fit, populate cache and inform novelty filter about all centroids
                for i in range(self.kmeans_n_clusters):
                    # Check if cluster is truly populated (some might be empty if n_samples < n_clusters was forced)
                    # However, .fit() should assign all points and thus all cluster_centers_ should be valid.
                    # A more robust check would be to see if 'labels_' contains 'i'.
                    # For now, assume all 'n_clusters' are initialized by 'fit'.
                    self.cluster_active[i] = True # Mark all as potentially active
                    current_centroid = self.kmeans_model.cluster_centers_[i]
                    self._update_novelty_filter_and_cache(i, current_centroid, reason="initial fit")
                    was_centroid_updated_in_novelty_filter_this_call = True # Mark as updated
                    # Initial stats for clusters are mostly zero, they will be updated by assignments below
                    # Creation_frame_id for these clusters can be this frame_id, or we can refine
                    self.cluster_stats[self.cluster_ids[i]]['creation_frame_id'] = frame_id


                # Now that the model is fitted, predict for the current embedding (which was the last one added to buffer)
                assigned_kmeans_idx = self.kmeans_model.predict(flat_embedding)[0]
                # Fall through to common logic for assignment and stats update for this current embedding
            else:
                # Buffer not yet full
                return {
                    'assigned_cluster_id': "KC_BUFFERING", 
                    'assigned_cluster_centroid': None, 
                    'assigned_cluster_idx': -1,
                    'was_centroid_updated_in_novelty_filter': False # No update happened here
                }
        else: # kmeans_model_fitted_once is True
            # Ensure the embedding is in the correct shape (1, D) and type for KMeans
            current_embedding_for_fit = flat_embedding # Already shaped and typed
            self.kmeans_model.partial_fit(current_embedding_for_fit)
            assigned_kmeans_idx = self.kmeans_model.predict(current_embedding_for_fit)[0]

        # Common logic for after an embedding is assigned (either from initial fit's predict or partial_fit's predict)
        assigned_cluster_id_str = self.cluster_ids[assigned_kmeans_idx]
        assigned_centroid = self.kmeans_model.cluster_centers_[assigned_kmeans_idx]

        if not self.cluster_active[assigned_kmeans_idx]:
            # This case should primarily happen if a cluster wasn't deemed active after initial fit,
            # but now gets its first point via partial_fit.
            self.cluster_active[assigned_kmeans_idx] = True
            self.cluster_stats[assigned_cluster_id_str]['creation_frame_id'] = frame_id
            logger.info(f"KMeans cluster {assigned_cluster_id_str} (idx {assigned_kmeans_idx}) became active with frame {frame_id} (post-initial fit).")
            # Update novelty filter for this newly activated cluster centroid
            self._update_novelty_filter_and_cache(assigned_kmeans_idx, assigned_centroid, reason="newly active")
            was_centroid_updated_in_novelty_filter_this_call = True # Mark as updated

        self.cluster_stats[assigned_cluster_id_str]['count'] += 1
        self.cluster_stats[assigned_cluster_id_str]['last_seen_frame_id'] = frame_id
        self.cluster_stats[assigned_cluster_id_str]['samples'].append(frame_id)

        # Check for centroid changes for the *assigned* cluster and update NoveltyFilter if needed
        # Note: Kmeans `partial_fit` can shift multiple centroids, not just the assigned one.
        # So, we should iterate through all active clusters.
        for i in range(self.kmeans_n_clusters):
            if self.cluster_active[i]: # Only check active clusters
                current_centroid_in_kmeans = self.kmeans_model.cluster_centers_[i]
                cached_centroid = self.cluster_centroids_cache[i]
                
                # np.all(cached_centroid == 0) could be initial state, always update if so
                # or if it was np.inf from a previous version.
                # A simpler check: if it's active and not yet cached properly from initial fit or different.
                is_initial_unpopulated_cache = np.all(cached_centroid == 0) # Default from np.zeros init

                distance = np.linalg.norm(current_centroid_in_kmeans - cached_centroid)
                
                # Update if distance is significant OR if it's an active cluster whose centroid we haven't cached properly yet
                # (The initial fit loop should handle caching for all clusters initially)
                # This condition is now focused on changes after the initial fit.
                if distance > self.centroid_update_threshold:
                    self._update_novelty_filter_and_cache(i, current_centroid_in_kmeans, reason=f"centroid shift (dist: {distance:.4f})")
                    was_centroid_updated_in_novelty_filter_this_call = True # Mark as updated
        
        return {
            'assigned_cluster_id': assigned_cluster_id_str, 
            'assigned_cluster_centroid': assigned_centroid, 
            'assigned_cluster_idx': assigned_kmeans_idx,
            'was_centroid_updated_in_novelty_filter': was_centroid_updated_in_novelty_filter_this_call
        }

    def get_cluster_info(self, cluster_id_str: str) -> dict | None:
        """Returns statistics for a given KMeans cluster ID."""
        return self.cluster_stats.get(cluster_id_str)

    def get_all_cluster_ids(self) -> list[str]:
        """Returns all managed KMeans cluster string IDs."""
        return self.cluster_ids
    
    def get_active_cluster_centroids(self) -> dict[str, np.ndarray]:
        """Returns a dictionary of active cluster_id_str -> centroid vector."""
        active_centroids = {}
        for i in range(self.kmeans_n_clusters):
            if self.cluster_active[i]:
                active_centroids[self.cluster_ids[i]] = self.kmeans_model.cluster_centers_[i]
        return active_centroids

    def get_state(self) -> dict:
        """Returns the current state of the Clustering module for checkpointing."""
        # MiniBatchKMeans model is picklable.
        # Deques are picklable.
        state = {
            'embedding_dim': self.embedding_dim,
            'kmeans_n_clusters': self.kmeans_n_clusters,
            'kmeans_constructor_batch_size': self.kmeans_constructor_batch_size,
            'centroid_update_threshold': self.centroid_update_threshold,
            'kmeans_model_state': self.kmeans_model, # Direct pickling of the model
            'cluster_centroids_cache': self.cluster_centroids_cache,
            'cluster_active': self.cluster_active,
            'cluster_ids': self.cluster_ids, # Though typically derived, saving makes restore exact
            'cluster_stats': self.cluster_stats, # Dict of deques, should be fine
            'initial_embeddings_buffer': list(self.initial_embeddings_buffer), # Convert deque if it was one, or keep as list
            'kmeans_model_fitted_once': self.kmeans_model_fitted_once,
            # 'next_kmeans_cluster_id_num' isn't explicitly used, cluster_ids are f"KC-{i}"
            # random_state used for MiniBatchKMeans init is part of its state if pickled.
        }
        logger.info(f"Clustering get_state called. Model fitted: {self.kmeans_model_fitted_once}. Clusters active: {sum(self.cluster_active)}/{self.kmeans_n_clusters}")
        return state

    def load_state(self, state: dict, novelty_filter_instance):
        """
        Loads the state into the Clustering module from a checkpoint.
        Requires the novelty_filter_instance to be passed in as it's not part of the state.
        """
        self.embedding_dim = state['embedding_dim']
        self.kmeans_n_clusters = state['kmeans_n_clusters']
        self.kmeans_constructor_batch_size = state['kmeans_constructor_batch_size']
        self.centroid_update_threshold = state['centroid_update_threshold']
        
        self.kmeans_model = state['kmeans_model_state']
        self.cluster_centroids_cache = state['cluster_centroids_cache']
        self.cluster_active = state['cluster_active']
        self.cluster_ids = state['cluster_ids']
        self.cluster_stats = state['cluster_stats']
        self.initial_embeddings_buffer = list(state['initial_embeddings_buffer']) # Ensure it's a list
        self.kmeans_model_fitted_once = state['kmeans_model_fitted_once']

        # Re-assign novelty_filter if provided (it's a dependency, not part of serialized state)
        if novelty_filter_instance:
            self.novelty_filter = novelty_filter_instance
        else:
            logger.error("NoveltyFilter instance was not provided during Clustering.load_state(). Operations requiring it will fail.")
            # Or raise an error: raise ValueError("NoveltyFilter instance is required to load Clustering state.")

        # Sanity check: Ensure loaded model's n_clusters matches
        if hasattr(self.kmeans_model, 'n_clusters') and self.kmeans_model.n_clusters != self.kmeans_n_clusters:
            logger.warning(f"Loaded KMeans model n_clusters ({self.kmeans_model.n_clusters}) "
                           f"differs from config ({self.kmeans_n_clusters}). This might indicate issues.")
        
        # If the model was fitted, centroids should exist.
        # If the LSH in novelty_filter needs to be rebuilt with these centroids,
        # it's assumed the main checkpointing logic will handle that by calling
        # novelty_filter.add_cluster_centroid for each active cluster after all loads.
        # However, if cluster_centroids_cache is accurate, we can use it.
        # For simplicity, we assume that if kmeans_model_fitted_once is true,
        # the novelty_filter should already know about these centroids from previous operations OR
        # the main checkpoint loading sequence will re-populate it.

        logger.info(f"Clustering load_state called. Model fitted: {self.kmeans_model_fitted_once}. Restored {sum(self.cluster_active)} active clusters.")
        logger.info(f"  Initial buffer size: {len(self.initial_embeddings_buffer)}")


# Example Usage (for testing the module directly):
if __name__ == '__main__':
    logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(name)s - %(message)s')
    logger.info("--- Clustering (MiniBatchKMeans) Test ---")

    # Mock NoveltyFilter for testing purposes
    class MockNoveltyFilter:
        def __init__(self):
            self.known_centroids = {}
            logger.info("MockNoveltyFilter initialized.")

        def add_cluster_centroid(self, cluster_id: str, centroid_embedding: np.ndarray):
            self.known_centroids[cluster_id] = centroid_embedding
            logger.info(f"MockNoveltyFilter: Added/Updated centroid for {cluster_id}. Total known: {len(self.known_centroids)}")

        def check_novelty(self, frame_embedding: np.ndarray) -> tuple[bool, str | None, float | None]:
            # Simplified: if no known centroids, it's novel. Otherwise, not novel and closest to first known.
            if not self.known_centroids:
                return True, None, None
            
            min_dist = float('inf')
            nearest_c = None
            for cid, c_emb in self.known_centroids.items():
                dist = np.linalg.norm(frame_embedding - c_emb)
                if dist < min_dist:
                    min_dist = dist
                    nearest_c = cid
            # Arbitrary threshold for this mock's novelty
            is_novel = min_dist > 0.5 
            return is_novel, nearest_c, min_dist

    mock_nf = MockNoveltyFilter()

    test_embedding_dim = 64 # Smaller for easier testing
    test_kmeans_n_clusters = 3 # Reduced for quicker testing of buffering
    test_kmeans_batch_size = 5 # Constructor batch size
    test_centroid_update_threshold = 0.01

    cluster_manager = Clustering(
        novelty_filter=mock_nf,
        embedding_dim=test_embedding_dim,
        kmeans_n_clusters=test_kmeans_n_clusters,
        kmeans_batch_size=test_kmeans_batch_size,
        centroid_update_threshold=test_centroid_update_threshold,
        random_state=42 
    )

    logger.info("\n--- Processing Embeddings ---")
    embeddings_group1 = [np.random.rand(test_embedding_dim) * 0.1 + np.array([1]*test_embedding_dim) for _ in range(5)]
    embeddings_group2 = [np.random.rand(test_embedding_dim) * 0.1 + np.array([5]*test_embedding_dim) for _ in range(5)]
    embeddings_group3 = [np.random.rand(test_embedding_dim) * 0.1 + np.array([10]*test_embedding_dim) for _ in range(5)]
    all_embeddings = embeddings_group1 + embeddings_group2 + embeddings_group3 # Added more varied embeddings

    frame_counter = 0
    results_log = []
    for i, emb in enumerate(all_embeddings):
        frame_counter +=1
        # Simulate novelty check (not strictly needed for this test of Clustering, but good for flow)
        # is_glob_novel, near_glob_cid, glob_dist = mock_nf.check_novelty(emb)
        # logger.debug(f"Frame {frame_counter}: Global Novelty (mock): {is_glob_novel}, Near: {near_glob_cid}, Dist: {glob_dist}")

        assigned_cid, assigned_cent, assigned_idx = cluster_manager.process_embedding(emb, frame_id=frame_counter)
        results_log.append({
            "frame": frame_counter, "id": assigned_cid, "idx": assigned_idx, 
            "cent_ جزء": assigned_cent[:3] if assigned_cent is not None else None
        })
        logger.info(f"Frame {frame_counter}: -> Result: ID={assigned_cid}, Index={assigned_idx}, Centroid={assigned_cent[:3] if assigned_cent is not None else 'N/A'}...")
        
        if cluster_manager.kmeans_model_fitted_once and assigned_cid not in ["KC_BUFFERING", "KC_ERROR_SHAPE", "KC_ERROR_FIT"] :
            cluster_info = cluster_manager.get_cluster_info(assigned_cid)
            if cluster_info: # Ensure cluster_info is not None
                 logger.info(f"  Stats for {assigned_cid}: Count={cluster_info['count']}, LastSeen={cluster_info['last_seen_frame_id']}")
        
    logger.info("\n--- Processing Results Log ---")
    for res in results_log:
        logger.info(f"  {res}")

    logger.info("\n--- Final Cluster States (after all processing) ---")
    for kc_id in cluster_manager.get_all_cluster_ids():
        info = cluster_manager.get_cluster_info(kc_id)
        if info and info['count'] > 0:
            logger.info(f"Cluster {kc_id}: Count={info['count']}, LastSeen={info['last_seen_frame_id']}, CreationFrame={info['creation_frame_id']}")
            logger.info(f"  Final Centroid (from KMeans model): {cluster_manager.kmeans_model.cluster_centers_[int(kc_id.split('-')[1])][:3]}...")
            logger.info(f"  Cached Centroid (in Clustering):   {cluster_manager.cluster_centroids_cache[int(kc_id.split('-')[1])][:3]}...")
            assert np.allclose(cluster_manager.kmeans_model.cluster_centers_[int(kc_id.split('-')[1])], cluster_manager.cluster_centroids_cache[int(kc_id.split('-')[1])]), \
                f"Mismatch for {kc_id}: KMeans model centroid and cached centroid should be very close if updated."

    logger.info(f"\nMock Novelty Filter ended up with {len(mock_nf.known_centroids)} centroids: {list(mock_nf.known_centroids.keys())}")
    
    # Test processing an embedding with wrong shape
    logger.info("\n--- Testing bad embedding shape ---")
    bad_emb = np.random.rand(test_embedding_dim, 2) # Wrong shape
    assigned_cid, _, _ = cluster_manager.process_embedding(bad_emb, frame_id=frame_counter+1)
    assert assigned_cid == "KC_ERROR_SHAPE"
    logger.info("Test for bad embedding shape: Passed (KC_ERROR_SHAPE returned).")
    
    # Test case where initial fit might fail (e.g. k too high for distinct points)
    # This is harder to reliably trigger without specific data.
    # The current error handling for fit ValueError is a start.

    logger.info("\nClustering (MiniBatchKMeans) test completed.") 