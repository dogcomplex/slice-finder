import time
import json # For potential future validation or detailed logging
import numpy as np
from collections import deque
import random # For train/val split
import logging

logger = logging.getLogger(__name__)

# from .clustering import Clustering # If in same directory
# from .utils import validate_manifest # Assuming a utils.py for schema validation

class SliceLifecycleManager:
    def __init__(self, config: dict):
        """
        Manages the lifecycle of slices: creation and manifest emission based on KMeans cluster stability.
        Args:
            config (dict): Configuration dictionary (parsed from config.yaml).
        """
        self.config = config

        # Stores data about ongoing slice candidates, mapping from kmeans_cluster_id (e.g., "KC-0")
        # to a dictionary holding its state and samples.
        self.active_slice_candidates = {}
        
        self.next_slice_id_num = 0  # Counter for generating S-0, S-1, ...
        self.ready_manifests_queue = deque() # Holds fully prepared manifests ready for publishing

        # Key thresholds from config
        self.m_min = int(config.get('min_slice_size', 2000))
        self.p_min = float(config.get('purity_threshold', 0.95)) # Purity currently assumed for MVP
        self.default_schema_version = int(config.get('manifest_schema_version', 4))
        
        # Max samples to store per slice candidate for manifest generation.
        # Store a bit more than M_min to ensure enough for train/val split even if it triggers right at M_min.
        self.max_samples_per_candidate = int(self.m_min * 1.5) 


        logger.info("SliceLifecycleManager initialized.")
        logger.info(f"  Min Slice Size (M_min): {self.m_min}")
        logger.info(f"  Purity Threshold (P_min): {self.p_min} (MVP: Purity check is simplified/assumed)")
        logger.info(f"  Max samples to store per candidate for manifest: {self.max_samples_per_candidate}")

    def _generate_slice_id(self) -> str:
        """Generates a unique slice ID like S-0, S-1, etc."""
        s_id = f"S-{self.next_slice_id_num}"
        self.next_slice_id_num += 1
        return s_id

    def process_frame_info(self, 
                           frame_id: int, 
                           timestamp: float, 
                           embedding: np.ndarray, # embedding might be used for future purity/consistency checks
                           assigned_kmeans_cluster_id: str, 
                           is_novel_vs_kmeans: bool, # May be used for heuristics later
                           distance_to_nearest_kmeans_centroid: float | None):
        """
        Processes information about a frame's assignment to a KMeans cluster.
        Updates slice candidates and checks if any are ready for manifest emission.
        """
        # Ignore if clustering is still buffering or encountered an error
        if assigned_kmeans_cluster_id in ["KC_BUFFERING", "KC_ERROR_SHAPE", "KC_ERROR_FIT"] or assigned_kmeans_cluster_id is None:
            # logger.debug(f"SLM: Skipping frame {frame_id}, KMC_ID is {assigned_kmeans_cluster_id}")
            return

        candidate_data = self.active_slice_candidates.get(assigned_kmeans_cluster_id)

        if not candidate_data:
            # This KMeans cluster is seen for the first time by SLM, create a new slice candidate
            unique_s_id = self._generate_slice_id()
            candidate_data = {
                'unique_slice_id': unique_s_id,
                'kmeans_cluster_id': assigned_kmeans_cluster_id,
                'creation_frame_id': frame_id,
                'creation_timestamp': timestamp,
                'frame_samples': deque(maxlen=self.max_samples_per_candidate),
                'current_sample_count': 0, # Total frames assigned to this KC cluster since it became a candidate
                'manifest_emitted': False,
                'last_seen_frame_id': frame_id,
                'first_sample_frame_id': frame_id # Frame ID of the first sample collected for *this* candidate
            }
            self.active_slice_candidates[assigned_kmeans_cluster_id] = candidate_data
            logger.info(f"New slice candidate {candidate_data['unique_slice_id']} created, tracking KMeans cluster {assigned_kmeans_cluster_id} (from frame {frame_id}).")

        # Update common stats for the candidate
        candidate_data['last_seen_frame_id'] = frame_id
        
        # If manifest has not been emitted, collect samples and check for readiness
        if not candidate_data['manifest_emitted']:
            candidate_data['frame_samples'].append(frame_id) # Store the actual frame ID
            candidate_data['current_sample_count'] += 1
            
            logger.debug(f"Slice candidate {candidate_data['unique_slice_id']} (KC: {assigned_kmeans_cluster_id}): sample count {candidate_data['current_sample_count']}/{self.m_min}.")

            # F-5: Check for slice readiness (M_min and P_min)
            # For MVP, purity (P_min) is assumed to be met if M_min is met.
            if candidate_data['current_sample_count'] >= self.m_min:
                logger.info(f"Slice candidate {candidate_data['unique_slice_id']} (KC: {assigned_kmeans_cluster_id}) reached min size {self.m_min}. Preparing manifest.")
                
                manifest = self._create_manifest(candidate_data, frame_id, timestamp)
                self.ready_manifests_queue.append(manifest)
                
                candidate_data['manifest_emitted'] = True # Mark as emitted to avoid re-triggering for this version
                candidate_data['manifest_emission_frame_id'] = frame_id # Track when it was emitted
                logger.info(f"Manifest for slice {candidate_data['unique_slice_id']} (KC: {assigned_kmeans_cluster_id}) queued. Total samples in manifest: {len(candidate_data['frame_samples'])}.")
        # else:
            # Manifest already emitted for this slice candidate.
            # Future work: Implement F-7 (re-emission on significant change)
            # logger.debug(f"Slice {candidate_data['unique_slice_id']} (KC: {assigned_kmeans_cluster_id}) already has a manifest emitted.")

    def _create_manifest(self, candidate_data: dict, emission_frame_id: int, emission_timestamp: float) -> dict:
        """
        Generates a slice.ready manifest dictionary.
        Implements F-6 (train/val split).
        """
        samples_for_manifest = list(candidate_data['frame_samples']) # Use a copy of collected samples
        
        # F-6: Train/validation split (60/40)
        random.shuffle(samples_for_manifest) # Shuffle for random split
        split_idx = int(len(samples_for_manifest) * 0.60)
        train_samples = samples_for_manifest[:split_idx]
        validation_samples = samples_for_manifest[split_idx:]

        manifest = {
            "slice_id": candidate_data['unique_slice_id'],
            "parent_slice_id": None, # No parent for MVP
            "samples_train": train_samples,
            "samples_validation": validation_samples,
            "hyperparameters": {"lr": 1e-4, "epochs": 3}, # Example placeholder
            "schema_version": self.default_schema_version,
            "slice_metadata": {
                "kmeans_cluster_id": candidate_data['kmeans_cluster_id'],
                "slice_creation_frame_id": candidate_data['creation_frame_id'],
                "manifest_emission_frame_id": emission_frame_id,
                "manifest_emission_timestamp": emission_timestamp,
                "total_samples_in_slice_at_emission": candidate_data['current_sample_count'],
                "first_sample_frame_id_in_manifest": candidate_data['first_sample_frame_id'],
                 # Purity is assumed 1.0 for MVP
                "assumed_purity_at_emission": 1.0 
            }
        }
        logger.debug(f"Created manifest for slice {manifest['slice_id']}: {len(train_samples)} train, {len(validation_samples)} val samples.")
        return manifest

    def get_ready_manifests(self) -> list[dict]:
        """
        Returns a list of all manifests currently in the ready queue and clears the queue.
        """
        manifests = []
        while self.ready_manifests_queue:
            manifests.append(self.ready_manifests_queue.popleft())
        
        if manifests:
            logger.info(f"Retrieved {len(manifests)} ready manifest(s) from queue.")
        return manifests

    def log_emitted_manifest_summary(self):
        logger.info("\n--- Summary of Emitted Slice Manifests ---")
        emitted_count = 0
        if not self.active_slice_candidates:
            logger.info("  No slice candidates were processed.")
        else:
            for kc_id, candidate_data in self.active_slice_candidates.items():
                if candidate_data.get('manifest_emitted', False):
                    emitted_count +=1
                    logger.info(f"  Slice ID: {candidate_data['unique_slice_id']} (from KC: {candidate_data['kmeans_cluster_id']})")
                    logger.info(f"    Emitted at frame: {candidate_data.get('manifest_emission_frame_id', 'N/A')}")
                    # To get the actual total samples in the *emitted manifest*, it's better to store it or rely on manifest structure.
                    # current_sample_count at the moment of summary might be higher than when manifest was emitted.
                    # For simplicity, we can use the count at emission if we stored it, or recount from frame_samples if its maxlen was M_min.
                    # The manifest itself has 'total_samples_in_slice_at_emission' under slice_metadata.
                    logger.info(f"    Total samples at emission (from candidate data): {candidate_data.get('current_sample_count', 'N/A')} (Note: this is current count if not careful)") 
            if emitted_count == 0:
                logger.info("  No slice manifests were emitted (or candidates did not reach emission criteria). Emit count based on internal flag: {emitted_count}")
        logger.info(f"--- End of Summary (Found {emitted_count} manifests with 'manifest_emitted'=True) ---")

    def get_state(self) -> dict:
        """Returns the current state of the SliceLifecycleManager for checkpointing."""
        # Deques are picklable. SliceManifest (if it becomes a dataclass) should also be.
        # For active_slice_candidates, ensure all contained structures (like deques) are picklable.
        state = {
            'config': self.config, # Save the config used at init for consistency
            'active_slice_candidates': self.active_slice_candidates,
            'next_slice_id_num': self.next_slice_id_num,
            'ready_manifests_queue': self.ready_manifests_queue, # Deque of manifests
            'm_min': self.m_min,
            'p_min': self.p_min,
            'default_schema_version': self.default_schema_version,
            'max_samples_per_candidate': self.max_samples_per_candidate
        }
        logger.info(f"SliceLifecycleManager get_state called. Active candidates: {len(self.active_slice_candidates)}, Ready manifests: {len(self.ready_manifests_queue)}")
        return state

    def load_state(self, state: dict):
        """Loads the state into the SliceLifecycleManager from a checkpoint."""
        self.config = state.get('config', self.config) # Load config, or keep current if not in state
        self.active_slice_candidates = state['active_slice_candidates']
        self.next_slice_id_num = state['next_slice_id_num']
        self.ready_manifests_queue = state['ready_manifests_queue']
        
        # Restore key parameters from state, overriding any from a potentially different initial config
        self.m_min = state.get('m_min', self.m_min)
        self.p_min = state.get('p_min', self.p_min)
        self.default_schema_version = state.get('default_schema_version', self.default_schema_version)
        self.max_samples_per_candidate = state.get('max_samples_per_candidate', self.max_samples_per_candidate)

        logger.info(f"SliceLifecycleManager load_state called. Restored {len(self.active_slice_candidates)} active_slice_candidates.")
        logger.info(f"  Next Slice ID num: {self.next_slice_id_num}. Manifests in queue: {len(self.ready_manifests_queue)}.")
        logger.info(f"  Restored M_min: {self.m_min}, P_min: {self.p_min}, Max Samples: {self.max_samples_per_candidate}")


# --- Example Usage (for standalone testing, can be expanded) ---
if __name__ == '__main__':
    logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(name)s - %(module)s - %(message)s')
    
    mock_config = {
        'min_slice_size': 5, # Small for testing
        'purity_threshold': 0.95, # Not strictly used in MVP logic path here
        'manifest_schema_version': 4
    }
    slm = SliceLifecycleManager(config=mock_config)

    logger.info("--- SLM Test: Processing Frames ---")
    
    # Simulate some frames being processed and assigned to KMeans clusters
    # Frame data: (frame_id, timestamp, embedding (None for SLM test), assigned_kc_id, is_novel, dist)
    # is_novel and dist are not heavily used by this MVP SLM version yet.
    simulated_frames_data = [
        (100, time.time(), None, "KC-0", False, 0.1),
        (101, time.time(), None, "KC-0", False, 0.1),
        (102, time.time(), None, "KC-1", False, 0.2), # New KC cluster
        (103, time.time(), None, "KC-0", False, 0.1),
        (104, time.time(), None, "KC-1", False, 0.2),
        (105, time.time(), None, "KC-0", False, 0.1), # KC-0 reaches 4 samples
        (106, time.time(), None, "KC-1", False, 0.2), # KC-1 reaches 3 samples
        (107, time.time(), None, "KC-0", False, 0.1), # KC-0 reaches 5 samples (M_min), should emit
        (108, time.time(), None, "KC-1", False, 0.2),
        (109, time.time(), None, "KC-0", False, 0.1), # Should not re-emit for KC-0
        (110, time.time(), None, "KC-1", False, 0.2), # KC-1 reaches 5 samples, should emit
        (111, time.time(), None, "KC-1", False, 0.2), # Should not re-emit for KC-1
        (112, time.time(), None, "KC_BUFFERING", True, None) # Test skipping
    ]

    for frame_data in simulated_frames_data:
        fid, ts, emb, kc_id, is_nov, d = frame_data
        logger.debug(f"Test processing: Frame {fid}, KC_ID: {kc_id}")
        slm.process_frame_info(
            frame_id=fid, 
            timestamp=ts, 
            embedding=np.array([0.1] * 10) if emb is None else emb, # Mock embedding for SLM test
            assigned_kmeans_cluster_id=kc_id,
            is_novel_vs_kmeans=is_nov,
            distance_to_nearest_kmeans_centroid=d
        )
        
        ready_manifests = slm.get_ready_manifests()
        if ready_manifests:
            for manifest in ready_manifests:
                logger.info(f"** Manifest Ready (from test loop) for Slice ID: {manifest['slice_id']} **")
                # print(json.dumps(manifest, indent=2)) # Pretty print
    
    logger.info("--- SLM Test: Final State of Candidates ---")
    for kc_id, candidate in slm.active_slice_candidates.items():
        logger.info(f"  Candidate for KC: {kc_id}")
        logger.info(f"    Unique Slice ID: {candidate['unique_slice_id']}")
        logger.info(f"    Creation Frame: {candidate['creation_frame_id']}")
        logger.info(f"    Sample Count: {candidate['current_sample_count']}")
        logger.info(f"    Manifest Emitted: {candidate['manifest_emitted']}")
        if candidate['manifest_emitted']:
            logger.info(f"    Manifest Emission Frame: {candidate['manifest_emission_frame_id']}")
        logger.info(f"    Frame Samples collected: {list(candidate['frame_samples'])}")

    slm.log_emitted_manifest_summary() # Test the summary function
    logger.info("--- SLM Test Completed ---") 