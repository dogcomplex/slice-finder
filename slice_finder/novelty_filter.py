from datasketch import MinHash, MinHashLSH
import numpy as np
import logging

# Configure logging for the module
logger = logging.getLogger(__name__)

class NoveltyFilter:
    def __init__(self, novelty_threshold: float, embedding_dim: int, num_perm: int = 128, lsh_candidate_similarity_threshold: float = 0.5):
        """
        Initializes the Novelty Filter using MinHashLSH with random projections.
        Args:
            novelty_threshold (float): τ_new, the distance threshold for novelty.
                                     A frame is novel if its minimum distance to an existing cluster centroid
                                     (1 - Jaccard similarity of MinHashes) is greater than this threshold.
            embedding_dim (int): Dimensionality of the input embeddings.
            num_perm (int): Number of permutations for MinHash, also used as the number of random projections.
            lsh_candidate_similarity_threshold (float): Min Jaccard similarity for LSH to consider an item a candidate.
        """
        self.novelty_threshold = novelty_threshold # This is τ_new for the final decision
        self.embedding_dim = embedding_dim
        self.num_perm = num_perm
        self.lsh_candidate_similarity_threshold = lsh_candidate_similarity_threshold

        # Validate and use the direct LSH candidate similarity threshold
        if not (0 < self.lsh_candidate_similarity_threshold < 1):
            logger.warning(f"Configured LSH candidate similarity threshold {self.lsh_candidate_similarity_threshold:.4f} is outside (0,1). Adjusting to be within a safe range (0.01-0.99).")
            self.lsh_candidate_similarity_threshold = max(0.01, min(0.99, self.lsh_candidate_similarity_threshold))
        
        self.lsh = MinHashLSH(threshold=self.lsh_candidate_similarity_threshold, num_perm=self.num_perm)
        
        # Generate random projection vectors
        # These vectors are used to convert dense embeddings into binary fingerprints
        self.random_projections = np.random.randn(self.num_perm, self.embedding_dim)
        
        self.known_cluster_minhashes = {} # Stores cluster_id -> MinHash object for its centroid
        self.known_centroids_expanded = {} # Stores cluster_id -> full centroid vector for precise Jaccard

        logger.info(f"NoveltyFilter (LSH with Random Projections) initialized:")
        logger.info(f"  Novelty Distance Threshold (τ_new for final decision): {self.novelty_threshold:.4f}")
        logger.info(f"  LSH Jaccard Similarity Threshold for candidacy: {self.lsh_candidate_similarity_threshold:.4f}")
        logger.info(f"  Embedding Dimension: {self.embedding_dim}")
        logger.info(f"  Number of Permutations/Projections: {self.num_perm}")

    def _create_minhash(self, embedding: np.ndarray) -> MinHash | None:
        """
        Creates a MinHash from a dense embedding using random projections.
        Projects the embedding onto random hyperplanes and uses the signs of these projections
        to form a binary fingerprint, which is then MinHashed.
        """
        if embedding.ndim == 2 and embedding.shape[0] == 1: # Ensure it's a 1D vector
            embedding = embedding.flatten()
        
        if embedding.shape[0] != self.embedding_dim:
            logger.error(f"Embedding dimension {embedding.shape[0]} does not match expected {self.embedding_dim}. Cannot create MinHash.")
            return None
        
        # Project the embedding onto the random vectors
        projected_vector = np.dot(self.random_projections, embedding)
        
        # Convert to a binary hash (1 if > 0, else 0)
        binary_fingerprint = (projected_vector > 0).astype(np.uint8)
        
        m = MinHash(num_perm=self.num_perm)
        for i, bit in enumerate(binary_fingerprint):
            # Create a unique feature string for each bit position and value
            feature = f"p{i}_b{bit}".encode('utf-8')
            m.update(feature)
        return m

    def add_cluster_centroid(self, cluster_id: str, centroid_vector: np.ndarray):
        """
        Adds a cluster's centroid to the LSH index and the expanded centroid cache.
        If the cluster_id already exists, its vector in the expanded cache is updated,
        and its entry in known_cluster_minhashes is updated with the new MinHash.
        Its MinHash in the LSH index is NOT updated if the key already exists (LSH for candidacy).
        """
        if centroid_vector.ndim == 1:
            centroid_vector = centroid_vector.reshape(1, -1)
        
        minhash = self._calculate_minhash(centroid_vector)
        if minhash is None:
            logger.warning(f"Could not create MinHash for cluster {cluster_id}. Skipping add/update.")
            return

        # Always update the expanded centroid vector for accurate Jaccard calculation later
        self.known_centroids_expanded[cluster_id] = centroid_vector[0]
        # Always update the known_cluster_minhashes with the latest minhash
        self.known_cluster_minhashes[cluster_id] = minhash
        
        if cluster_id not in self.lsh.keys: # Check if key already exists in LSH
            logger.debug(f"Adding new cluster {cluster_id} to LSH, expanded cache, and MinHash cache.")
            self.lsh.insert(cluster_id, minhash)
        else:
            # Key already exists in LSH. We've updated its expanded vector and its entry in known_cluster_minhashes.
            # LSH structure itself retains the original MinHash for this key (LSH for candidacy).
            logger.debug(f"Cluster {cluster_id} already in LSH. Updated its vector in expanded cache and its entry in MinHash cache. LSH MinHash not changed.")

    def _calculate_minhash(self, embedding_vector: np.ndarray) -> MinHash | None:
        """Calculates the MinHash for a given embedding vector."""
        if embedding_vector.ndim == 1:
            embedding_vector = embedding_vector.reshape(1, -1)
        
        if embedding_vector.shape[1] != self.embedding_dim:
            logger.error(f"Embedding dimension {embedding_vector.shape[1]} does not match expected {self.embedding_dim}. Cannot create MinHash.")
            return None
        
        # Project the embedding onto the random vectors
        projected_vector = np.dot(self.random_projections, embedding_vector.T)
        
        # Convert to a binary hash (1 if > 0, else 0)
        # Ensure binary_fingerprint is a 1D boolean array
        binary_fingerprint = (projected_vector.flatten() > 0) 
        
        m = MinHash(num_perm=self.num_perm)
        active_features_count = 0
        for i, is_active in enumerate(binary_fingerprint):
            if is_active: # Only add features for 'active' bits (projection > 0)
                feature = f"feat_{i}".encode('utf-8') # Feature is the dimension index
                m.update(feature)
                active_features_count += 1
        
        if active_features_count == 0:
            logger.debug(f"Calculated MinHash is empty (all projections <= 0 or no active features). Embedding vector (first 3): {embedding_vector[0, :3] if embedding_vector.size > 0 else 'N/A'}")
        else:
            logger.debug(f"Calculated MinHash with {active_features_count} active features. First 3 embedding values: {embedding_vector[0, :3] if embedding_vector.size > 0 else 'N/A'}")
        return m

    def check_novelty(self, frame_embedding: np.ndarray) -> tuple[bool, str | None, float | None]:
        """
        Checks if the given frame embedding is novel compared to known cluster centroids.
        Returns: 
            is_novel (bool): True if the frame is considered novel.
            nearest_cluster_id (str | None): ID of the most similar cluster if not novel, else None.
            min_distance (float | None): The distance (1 - Jaccard) to the nearest cluster. None if no clusters or error.
        """
        # Use known_cluster_minhashes as the source of truth for existing clusters for this check
        if not self.known_cluster_minhashes: 
            logger.debug("No known cluster centroids in known_cluster_minhashes. Frame is considered novel by default.")
            return {
                'is_novel': True, 
                'nearest_known_cluster_id': None, 
                'min_jaccard_distance_to_known': None,
                'lsh_candidate_keys': []
            }
            
        query_minhash = self._calculate_minhash(frame_embedding) # Corrected method name
        if query_minhash is None:
            logger.warning("Could not create MinHash for query embedding. Assuming novel.")
            return {
                'is_novel': True, 
                'nearest_known_cluster_id': None, 
                'min_jaccard_distance_to_known': None,
                'lsh_candidate_keys': []
            }

        candidate_cluster_ids = self.lsh.query(query_minhash)
        logger.debug(f"LSH query for candidates returned: {candidate_cluster_ids}")

        if not candidate_cluster_ids:
            logger.debug("No candidates from LSH. Frame considered novel.")
            # To provide a min_distance, we could compare against all known_cluster_minhashes, 
            # but that would be slow and defeat the purpose of LSH for this specific return path.
            return {
                'is_novel': True, 
                'nearest_known_cluster_id': None, 
                'min_jaccard_distance_to_known': None, # Or calculate against all if strictly needed
                'lsh_candidate_keys': list(candidate_cluster_ids) # Empty list
            }

        min_observed_distance = float('inf')
        most_similar_cluster_id = None
        
        for cluster_id in candidate_cluster_ids:
            if cluster_id in self.known_cluster_minhashes:
                cluster_minhash = self.known_cluster_minhashes[cluster_id]
                
                # Debug: Log cardinalities
                query_cardinality = query_minhash.count()
                cluster_cardinality = cluster_minhash.count()
                logger.debug(f"  Comparing with {cluster_id}: Query MinHash card={query_cardinality}, Cluster MinHash card={cluster_cardinality}")

                if query_cardinality == 0 or cluster_cardinality == 0:
                    logger.warning(f"  MinHash for query or cluster {cluster_id} is empty. Cannot compute Jaccard. Treating as max distance.")
                    jaccard_similarity = 0.0 # Leads to distance = 1.0
                else:
                    jaccard_similarity = query_minhash.jaccard(cluster_minhash)
                
                if not (0.0 <= jaccard_similarity <= 1.0):
                    logger.error(f"  !!! Jaccard similarity for {cluster_id} is OUT OF BOUNDS: {jaccard_similarity:.4f}. Clamping to 0.0 (max distance).")
                    jaccard_similarity = 0.0 # Treat as maximally dissimilar if out of bounds
                
                distance = 1.0 - jaccard_similarity
                logger.debug(f"  Comparing with candidate {cluster_id}: Jaccard Sim = {jaccard_similarity:.4f}, Dist = {distance:.4f}")
                if distance < min_observed_distance:
                    min_observed_distance = distance
                    most_similar_cluster_id = cluster_id
            else:
                logger.warning(f"Cluster ID {cluster_id} from LSH query not in known_cluster_minhashes. This shouldn't happen.")
        
        if most_similar_cluster_id is None:
            # This implies LSH returned candidates, but none were in our known_cluster_minhashes dict (problematic)
            # or min_observed_distance remained inf (e.g. error in Jaccard computation, though unlikely with MinHash objects)
            logger.warning("LSH returned candidates, but no valid similar cluster found after Jaccard check. Assuming novel.")
            return {
                'is_novel': True, 
                'nearest_known_cluster_id': None, 
                'min_jaccard_distance_to_known': None, # min_observed_distance is inf
                'lsh_candidate_keys': list(candidate_cluster_ids)
            }

        # Final novelty decision based on the minimum observed distance to a candidate
        is_novel = min_observed_distance > self.novelty_threshold
        
        logger.debug(f"Novelty check result: Min Distance = {min_observed_distance:.4f} to cluster {most_similar_cluster_id}. Novelty Threshold (τ_new) = {self.novelty_threshold:.4f}. Is Novel = {is_novel}")

        if is_novel:
            return {
                'is_novel': True, 
                'nearest_known_cluster_id': None, # Or most_similar_cluster_id if we want to report who it was closest to before being deemed novel
                'min_jaccard_distance_to_known': min_observed_distance,
                'lsh_candidate_keys': list(candidate_cluster_ids)
            }
        else:
            return {
                'is_novel': False, 
                'nearest_known_cluster_id': most_similar_cluster_id, 
                'min_jaccard_distance_to_known': min_observed_distance,
                'lsh_candidate_keys': list(candidate_cluster_ids)
            }

    def remove_cluster_centroid(self, cluster_id: str):
        """
        Removes a cluster's centroid from internal tracking.
        Note: Direct removal from MinHashLSH index is not straightforward.
        This method removes from known_cluster_minhashes and known_centroids_expanded.
        """
        if cluster_id in self.known_cluster_minhashes:
            del self.known_cluster_minhashes[cluster_id]
            logger.debug(f"Removed {cluster_id} from known_cluster_minhashes.")
        
        if cluster_id in self.known_centroids_expanded:
            del self.known_centroids_expanded[cluster_id]
            logger.debug(f"Removed {cluster_id} from known_centroids_expanded.")
        
        # TODO: Address removal from LSH index if critical. MinHashLSH does not support direct key removal.
        # One might need to rebuild LSH or maintain an active key set.
        if cluster_id in self.lsh.keys:
             # This is delving into internal structure and might be risky or not fully effective
             # For now, let's log that it would be removed if supported directly
             logger.info(f"LSH key removal for {cluster_id} is not directly supported by datasketch.MinHashLSH. Key still present in LSH index structure.")

    def get_lsh_index_size(self) -> int:
        """Returns the number of keys in the LSH index."""
        return len(self.lsh.keys)

    def get_state(self) -> dict:
        """Returns the current state of the NoveltyFilter for checkpointing."""
        # MinHashLSH objects are generally picklable.
        # MinHash objects are also picklable.
        state = {
            'novelty_threshold': self.novelty_threshold,
            'embedding_dim': self.embedding_dim,
            'num_perm': self.num_perm,
            'lsh_candidate_similarity_threshold': self.lsh_candidate_similarity_threshold,
            'random_projections': self.random_projections,
            'known_cluster_minhashes': self.known_cluster_minhashes,
            'known_centroids_expanded': self.known_centroids_expanded,
            # For LSH, we need to save the keys and their corresponding MinHashes
            # The LSH object itself can be pickled, but if we want to be more explicit
            # or handle cases where direct pickling might be problematic, we can reconstruct it.
            # For datasketch.MinHashLSH, direct pickling is usually fine.
            'lsh_index_state': self.lsh # Direct pickling
        }
        logger.info(f"NoveltyFilter get_state called. Known clusters: {len(self.known_cluster_minhashes)}")
        return state

    def load_state(self, state: dict):
        """Loads the state into the NoveltyFilter from a checkpoint."""
        self.novelty_threshold = state['novelty_threshold']
        self.embedding_dim = state['embedding_dim']
        self.num_perm = state['num_perm'] # Source of truth for num_perm for this instance
        self.lsh_candidate_similarity_threshold = state['lsh_candidate_similarity_threshold'] # Source of truth for threshold
        self.random_projections = state['random_projections']
        self.known_cluster_minhashes = state.get('known_cluster_minhashes', {}) # Handle missing key
        self.known_centroids_expanded = state.get('known_centroids_expanded', {}) # Handle missing key
        
        self.lsh = None # Initialize to None
        loaded_lsh_object = state.get('lsh_index_state')
        rebuild_lsh = True # Default to rebuilding

        if isinstance(loaded_lsh_object, MinHashLSH):
            logger.debug(f"Found MinHashLSH object in state with {len(loaded_lsh_object.keys)} keys.")
            # Check if the loaded LSH's threshold matches the current filter settings
            if hasattr(loaded_lsh_object, 'threshold'):
                if loaded_lsh_object.threshold == self.lsh_candidate_similarity_threshold:
                    # Threshold matches. We will use this LSH object.
                    # num_perm consistency will be implicitly checked by datasketch if/when
                    # MinHashes from self.known_cluster_minhashes are inserted or queried against it.
                    # For now, we assume if get_state was consistent, this is fine.
                    self.lsh = loaded_lsh_object
                    rebuild_lsh = False
                    logger.info(f"Using LSH object loaded from state. Threshold ({self.lsh.threshold:.4f}) matches configuration. Keys: {len(self.lsh.keys)}.")
                else:
                    logger.warning(f"Loaded LSH object's threshold ({loaded_lsh_object.threshold:.4f}) "
                                   f"differs from state's configured threshold ({self.lsh_candidate_similarity_threshold:.4f}). Rebuilding LSH.")
                    # rebuild_lsh remains True
            else:
                logger.warning("Loaded LSH object is missing 'threshold' attribute. Rebuilding LSH.")
                # rebuild_lsh remains True
        elif loaded_lsh_object is not None: # It exists but is not a MinHashLSH object
            logger.warning(f"LSH object in state is not of type MinHashLSH (type: {type(loaded_lsh_object)}). Rebuilding LSH.")
            # rebuild_lsh remains True
        else: # No LSH object in state
            logger.info("No LSH object found in state ('lsh_index_state' is missing or None). Rebuilding LSH.")
            # rebuild_lsh remains True

        if rebuild_lsh:
            logger.info(f"Re-initializing LSH index using num_perm={self.num_perm} and threshold={self.lsh_candidate_similarity_threshold:.4f}.")
            self.lsh = MinHashLSH(threshold=self.lsh_candidate_similarity_threshold, num_perm=self.num_perm)
            if not hasattr(self.lsh, 'threshold'):
                logger.error(f"CRITICAL DEBUG: Newly created LSH object in NoveltyFilter.load_state is missing 'threshold'. Type: {type(self.lsh)}")
            else:
                logger.info(f"CRITICAL DEBUG: Newly created LSH object in NoveltyFilter.load_state has threshold: {self.lsh.threshold}, type: {type(self.lsh)}")
            
            if not self.known_cluster_minhashes:
                logger.info("  No known cluster minhashes to insert into re-initialized LSH.")
            else:
                logger.info(f"  Re-inserting {len(self.known_cluster_minhashes)} known cluster minhashes into LSH...")
                inserted_count = 0
                for cluster_id, minhash_obj in self.known_cluster_minhashes.items():
                    if not isinstance(minhash_obj, MinHash): 
                        logger.error(f"  Item for '{cluster_id}' in known_cluster_minhashes is not a MinHash object (type: {type(minhash_obj)}). Skipping insertion.")
                        continue
                    
                    # Ensure MinHash's num_perm is compatible with LSH's num_perm
                    # MinHash objects store num_perm in an attribute, often .p or .num_perm
                    minhash_num_perm = getattr(minhash_obj, 'num_perm', None)
                    if minhash_num_perm is None: # Fallback for older datasketch or different attribute name
                         minhash_num_perm = getattr(minhash_obj, 'p', None)

                    if minhash_num_perm is None:
                        logger.error(f"  MinHash for '{cluster_id}' does not have a .num_perm or .p attribute. Cannot verify compatibility. Skipping insertion.")
                        continue

                    if minhash_num_perm != self.num_perm:
                        logger.error(f"  MinHash for '{cluster_id}' has num_perm={minhash_num_perm}, "
                                     f"but LSH is configured for num_perm={self.num_perm}. Skipping insertion. "
                                     "This may indicate a state consistency problem from when the state was saved.")
                        continue
                    
                    if cluster_id not in self.lsh: # MinHashLSH supports `__contains__`
                        try:
                            self.lsh.insert(cluster_id, minhash_obj)
                            inserted_count +=1
                        except Exception as e:
                             logger.error(f"  Error inserting MinHash for '{cluster_id}' into LSH: {e}. Skipping.")
                    else:
                        # This should ideally not happen if LSH is freshly initialized,
                        # but could if there are duplicate cluster_ids in known_cluster_minhashes.
                        logger.warning(f"  Cluster ID '{cluster_id}' already in LSH during re-initialization. MinHash not re-inserted.")
                logger.info(f"  Successfully inserted {inserted_count} out of {len(self.known_cluster_minhashes)} into re-initialized LSH. LSH now has {len(self.lsh.keys)} keys.")
        
        # Final check to ensure self.lsh is not None
        if self.lsh is None:
            logger.error("LSH object (self.lsh) is None after load_state. This should not happen. Defaulting to an empty LSH.")
            self.lsh = MinHashLSH(threshold=self.lsh_candidate_similarity_threshold, num_perm=self.num_perm)

        logger.info(f"NoveltyFilter load_state completed. LSH has {len(self.lsh.keys)} keys. Known MinHashes: {len(self.known_cluster_minhashes)}.")


# Example Usage (for testing the module directly):
if __name__ == '__main__':
    logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(name)s - %(message)s')
    logger.info("--- NoveltyFilter Test ---")

    # Configurable parameters (these would come from config.yaml in the main app)
    test_embedding_dim = 768 # Example: SigLIP base
    test_novelty_threshold = 0.7 # τ_new: if distance > 0.7, it's novel
    test_num_perm = 128

    novelty_detector = NoveltyFilter(
        novelty_threshold=test_novelty_threshold,
        embedding_dim=test_embedding_dim,
        num_perm=test_num_perm
    )

    # Create some dummy high-dimensional embeddings
    # Cluster C1 centroid
    centroid_c1 = np.random.rand(test_embedding_dim) * 2 - 1 
    novelty_detector.add_cluster_centroid("C1", centroid_c1)

    # Cluster C2 centroid (distinct from C1)
    centroid_c2 = np.random.rand(test_embedding_dim) * 2 - 1
    # Ensure it's somewhat different for a clearer test, though MinHash of projections handles similarity
    centroid_c2[test_embedding_dim//2:] *= -1 
    novelty_detector.add_cluster_centroid("C2", centroid_c2)

    logger.info("\n--- Testing Queries ---")
    # Query 1: An embedding very similar to C1
    query_emb_like_c1 = centroid_c1 + np.random.randn(test_embedding_dim) * 0.01 # Small noise
    is_novel, nearest_c, dist = novelty_detector.check_novelty(query_emb_like_c1)
    logger.info(f"Query similar to C1: Novel = {is_novel}, Nearest = {nearest_c}, Distance = {dist if dist is not None else 'N/A'} (Expected: False, C1, low dist)")

    # Query 2: A novel embedding (very different from C1 and C2)
    query_emb_novel = np.random.rand(test_embedding_dim) * 5 - 2.5 # Different scale and offset
    is_novel, nearest_c, dist = novelty_detector.check_novelty(query_emb_novel)
    logger.info(f"Query novel: Novel = {is_novel}, Nearest = {nearest_c}, Distance = {dist if dist is not None else 'N/A'} (Expected: True, None or high dist)")

    # Query 3: An embedding somewhat similar to C2
    query_emb_like_c2 = centroid_c2 + np.random.randn(test_embedding_dim) * 0.05
    is_novel, nearest_c, dist = novelty_detector.check_novelty(query_emb_like_c2)
    logger.info(f"Query similar to C2: Novel = {is_novel}, Nearest = {nearest_c}, Distance = {dist if dist is not None else 'N/A'} (Expected: False, C2, low dist)")

    # Query 4: An embedding that might be borderline
    # Create by taking C1 and making it more different
    query_emb_borderline = centroid_c1 + np.random.randn(test_embedding_dim) * 0.5 # Larger noise
    is_novel, nearest_c, dist = novelty_detector.check_novelty(query_emb_borderline)
    logger.info(f"Query borderline (vs C1, τ_new={test_novelty_threshold:.2f}): Novel = {is_novel}, Nearest = {nearest_c}, Distance = {dist if dist is not None else 'N/A'}")
    
    # Test with an empty LSH (first frame)
    logger.info("\n--- Testing with empty LSH ---")
    empty_novelty_detector = NoveltyFilter(
        novelty_threshold=test_novelty_threshold,
        embedding_dim=test_embedding_dim,
        num_perm=test_num_perm
    )
    first_frame_emb = np.random.rand(test_embedding_dim)
    is_novel, nearest_c, dist = empty_novelty_detector.check_novelty(first_frame_emb)
    logger.info(f"First frame to empty detector: Novel = {is_novel}, Nearest = {nearest_c}, Distance = {dist} (Expected: True, None, None)")
    empty_novelty_detector.add_cluster_centroid("C_first", first_frame_emb)
    is_novel, nearest_c, dist = empty_novelty_detector.check_novelty(first_frame_emb) # Check same frame again
    logger.info(f"Same first frame again: Novel = {is_novel}, Nearest = {nearest_c}, Distance = {dist if dist is not None else 'N/A'} (Expected: False, C_first, low dist)")

    logger.info("\n--- Test adding duplicate cluster ID (should update) ---")
    novelty_detector.add_cluster_centroid("C1", centroid_c1 + 0.1) # Update C1 slightly
    is_novel, nearest_c, dist = novelty_detector.check_novelty(centroid_c1 + 0.11) # Query with slightly shifted C1
    logger.info(f"Query near updated C1: Novel = {is_novel}, Nearest = {nearest_c}, Distance = {dist if dist is not None else 'N/A'}")

    logger.info("\n--- Test with problematic embedding dim ---")
    wrong_dim_embedding = np.random.rand(test_embedding_dim // 2)
    minhash_wrong = novelty_detector._create_minhash(wrong_dim_embedding)
    assert minhash_wrong is None, "MinHash should be None for wrong embedding dimension."
    logger.info("Test for wrong embedding dimension in _create_minhash: Passed (MinHash was None)")

    logger.info("NoveltyFilter test completed.")
