import json
import pandas as pd
import logging
from typing import Dict, List
from app.models.schemas import ErrorInstance, ErrorWeights
from app.core.config import settings

logger = logging.getLogger(__name__)

class PenaltyCalculator:
    def __init__(self):
        self.error_weights = self._load_error_weights()
        self.error_flags = self._load_error_flags()

    def _load_error_weights(self) -> Dict[str, ErrorWeights]:
        """Load error weights from JSON configuration file."""
        try:
            with open(settings.ERROR_WEIGHTS_FILE, 'r') as f:
                weights_data = json.load(f)

            error_weights = {}
            for error_type, weights in weights_data.items():
                error_weights[error_type] = ErrorWeights(
                    cw=weights['cw'],
                    tw=weights['tw'],
                    mw=weights['mw']
                )

            logger.info(f"Loaded error weights for {len(error_weights)} error types")
            return error_weights

        except Exception as e:
            logger.error(f"Failed to load error weights: {e}")
            # Return default weights
            return self._get_default_weights()

    def _load_error_flags(self) -> Dict[str, Dict]:
        """Load error flags and thresholds from CSV configuration file."""
        try:
            df = pd.read_csv(settings.ERROR_FLAGS_FILE)
            error_flags = {}

            for _, row in df.iterrows():
                error_name = row['ERROR_NAME']
                flag = row['FLAG'].upper() == 'YES'
                threshold = float(row.get('THRESHOLD_SECONDS', 1.0))

                error_flags[error_name] = {
                    'flag': flag,
                    'threshold': threshold
                }

            logger.info(f"Loaded error flags and thresholds for {len(error_flags)} error types")
            return error_flags

        except Exception as e:
            logger.error(f"Failed to load error flags: {e}")
            # Return default flags (all enabled with 1 second threshold)
            return {}

    def _get_default_weights(self) -> Dict[str, ErrorWeights]:
        """Return default error weights if configuration file is not available."""
        default_weights = {
            'NO_PERSON_DETECTED': ErrorWeights(cw=2.0, tw=0.5, mw=1.0),
            'MULTIPLE_PERSONS': ErrorWeights(cw=1.5, tw=0.3, mw=0.8),
            'MOBILE_PHONE_DETECTED': ErrorWeights(cw=2.5, tw=0.8, mw=1.5),
            'EYES_CLOSED_PROLONGED': ErrorWeights(cw=1.0, tw=0.4, mw=0.6),
            'GAZE_OFF_CENTER_PROLONGED': ErrorWeights(cw=0.8, tw=0.2, mw=0.4),
            'PERSON_SWITCH': ErrorWeights(cw=5.0, tw=2.0, mw=3.0),
            'LIP_SYNC_MISMATCH': ErrorWeights(cw=3.0, tw=1.0, mw=2.0),
        }
        return default_weights

    def should_flag_error(self, error_type: str) -> bool:
        """Check if an error type should be flagged based on configuration."""
        error_config = self.error_flags.get(error_type)
        if error_config:
            return error_config.get('flag', True)
        return True  # Default to True if not specified

    def get_error_threshold(self, error_type: str) -> float:
        """Get the threshold duration for an error type."""
        error_config = self.error_flags.get(error_type)
        if error_config:
            return error_config.get('threshold', 1.0)
        return 1.0  # Default threshold of 1 second

    def should_count_error_instance(self, error_type: str, duration: float) -> bool:
        """Check if an error instance should be counted based on duration threshold."""
        if not self.should_flag_error(error_type):
            return False

        threshold = self.get_error_threshold(error_type)
        should_count = duration >= threshold

        logger.debug(f"Error {error_type}: duration={duration:.2f}s, threshold={threshold:.2f}s, "
                    f"count={should_count}")

        return should_count

    def calculate_penalty(self, errors_summary: Dict[str, Dict[str, float]]) -> float:
        """
        Calculate total penalty based on error summary and configured weights.

        Formula: Penalty = cw*count + tw*total_time + mw*max_time (averaged across all errors)
        """
        if not errors_summary:
            return 0.0

        total_penalty = 0.0
        processed_errors = 0

        for error_type, stats in errors_summary.items():
            # Check if this error should be flagged
            if not self.should_flag_error(error_type):
                logger.debug(f"Skipping error {error_type} - not flagged for penalty")
                continue

            # Get weights and threshold for this error type
            weights = self.error_weights.get(error_type)
            if not weights:
                logger.warning(f"No weights found for error type: {error_type}, using default")
                weights = ErrorWeights(cw=1.0, tw=0.1, mw=0.5)

            threshold = self.get_error_threshold(error_type)

            # Extract statistics
            count = stats.get('count', 0)
            total_time = stats.get('total_time', 0.0)
            max_time = stats.get('max_time', 0.0)

            # Calculate penalty for this error type
            error_penalty = (
                weights.cw * count +
                weights.tw * total_time +
                weights.mw * max_time
            )

            total_penalty += error_penalty
            processed_errors += 1

            logger.info(f"Penalty calculation for {error_type}:")
            logger.info(f"  - Threshold: {threshold:.2f}s (errors below this were filtered)")
            logger.info(f"  - Count: {count} × {weights.cw} = {weights.cw * count:.2f}")
            logger.info(f"  - Total time: {total_time:.2f}s × {weights.tw} = {weights.tw * total_time:.2f}")
            logger.info(f"  - Max time: {max_time:.2f}s × {weights.mw} = {weights.mw * max_time:.2f}")
            logger.info(f"  - Error penalty: {error_penalty:.2f}")

        # Average penalty across all processed errors
        if processed_errors > 0:
            average_penalty = total_penalty / processed_errors
        else:
            average_penalty = 0.0

        logger.info(f"Total penalty: {total_penalty:.2f}, "
                   f"Processed errors: {processed_errors}, "
                   f"Average penalty: {average_penalty:.2f}")

        return average_penalty

    def calculate_genuinity_score(self, errors_summary: Dict[str, Dict[str, float]]) -> float:
        """
        Calculate genuinity score based on penalty.

        Formula: genuinity_score = max(0, 10 - penalty)
        """
        penalty = self.calculate_penalty(errors_summary)
        genuinity_score = max(0.0, settings.MAX_GENUINITY_SCORE - penalty)

        logger.info(f"Calculated genuinity score: {genuinity_score:.2f} "
                   f"(penalty: {penalty:.2f})")

        return genuinity_score

    def get_error_details(self, error_type: str) -> Dict:
        """Get detailed information about an error type."""
        weights = self.error_weights.get(error_type, ErrorWeights(cw=1.0, tw=0.1, mw=0.5))
        flagged = self.should_flag_error(error_type)
        threshold = self.get_error_threshold(error_type)

        return {
            'error_type': error_type,
            'weights': {
                'count_weight': weights.cw,
                'time_weight': weights.tw,
                'max_time_weight': weights.mw
            },
            'flagged': flagged,
            'threshold_seconds': threshold
        }

    def update_error_weights(self, error_type: str, cw: float, tw: float, mw: float) -> bool:
        """Update weights for a specific error type."""
        try:
            self.error_weights[error_type] = ErrorWeights(cw=cw, tw=tw, mw=mw)

            # Save to file
            weights_data = {}
            for err_type, weights in self.error_weights.items():
                weights_data[err_type] = {
                    'cw': weights.cw,
                    'tw': weights.tw,
                    'mw': weights.mw
                }

            with open(settings.ERROR_WEIGHTS_FILE, 'w') as f:
                json.dump(weights_data, f, indent=2)

            logger.info(f"Updated weights for {error_type}")
            return True

        except Exception as e:
            logger.error(f"Failed to update weights for {error_type}: {e}")
            return False

    def update_error_flag(self, error_type: str, flag: bool, threshold: float = None) -> bool:
        """Update flag status and threshold for a specific error type."""
        try:
            if error_type not in self.error_flags:
                self.error_flags[error_type] = {'flag': flag, 'threshold': threshold or 1.0}
            else:
                self.error_flags[error_type]['flag'] = flag
                if threshold is not None:
                    self.error_flags[error_type]['threshold'] = threshold

            # Save to CSV file
            df_data = []
            for err_type, err_config in self.error_flags.items():
                df_data.append({
                    'ERROR_NAME': err_type,
                    'FLAG': 'YES' if err_config['flag'] else 'NO',
                    'THRESHOLD_SECONDS': err_config['threshold']
                })

            df = pd.DataFrame(df_data)
            df.to_csv(settings.ERROR_FLAGS_FILE, index=False)

            logger.info(f"Updated configuration for {error_type}: flag={flag}, threshold={threshold}")
            return True

        except Exception as e:
            logger.error(f"Failed to update configuration for {error_type}: {e}")
            return False