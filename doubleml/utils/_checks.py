import inspect
import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
from sklearn import get_config
from sklearn.base import is_classifier, is_regressor
from sklearn.exceptions import UnsetMetadataPassedError
from sklearn.pipeline import Pipeline
from sklearn.utils.metadata_routing import MetadataRouter, get_routing_for_object, process_routing
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import has_fit_parameter

_PIPELINE_SAMPLE_WEIGHT_HINT = (
    "A Pipeline only passes sample weights to its steps with metadata routing enabled: "
    "call sklearn.set_config(enable_metadata_routing=True) and request the weights on the steps, "
    "e.g. step.set_fit_request(sample_weight=True)."
)


def _check_in_zero_one(value, name, include_zero=True, include_one=True):
    if not isinstance(value, float):
        raise TypeError(f"{name} must be of float type. {str(value)} of type {str(type(value))} was passed.")
    if include_zero & include_one:
        if (value < 0) | (value > 1):
            raise ValueError(f"{name} must be in [0,1]. {str(value)} was passed.")
    elif (not include_zero) & include_one:
        if (value <= 0) | (value > 1):
            raise ValueError(f"{name} must be in (0,1]. {str(value)} was passed.")
    elif include_zero & (not include_one):
        if (value < 0) | (value >= 1):
            raise ValueError(f"{name} must be in [0,1). {str(value)} was passed.")
    else:
        if (value <= 0) | (value >= 1):
            raise ValueError(f"{name} must be in (0,1). {str(value)} was passed.")
    return


def _check_integer(value, name, lower_bound=None, upper_bound=None):
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an integer. {str(value)} of type {str(type(value))} was passed.")
    if lower_bound is not None:
        if value < lower_bound:
            raise ValueError(f"{name} must be larger or equal to {lower_bound}. {str(value)} was passed.")
    if upper_bound is not None:
        if value > upper_bound:
            raise ValueError(f"{name} must be smaller or equal to {upper_bound}. {str(value)} was passed.")
    return


def _check_float(value, name, lower_bound=None, upper_bound=None):
    if not isinstance(value, float):
        raise TypeError(f"{name} must be of float type. {str(value)} of type {str(type(value))} was passed.")
    if lower_bound is not None:
        if value < lower_bound:
            raise ValueError(f"{name} must be larger or equal to {lower_bound}. {str(value)} was passed.")
    if upper_bound is not None:
        if value > upper_bound:
            raise ValueError(f"{name} must be smaller or equal to {upper_bound}. {str(value)} was passed.")


def _check_bool(value, name):
    if not isinstance(value, bool):
        raise TypeError(f"{name} has to be boolean. {str(value)} of type {str(type(value))} was passed.")


def _check_is_partition(smpls, n_obs):
    test_indices = np.concatenate([test_index for _, test_index in smpls])
    if len(test_indices) != n_obs:
        return False
    hit = np.zeros(n_obs, dtype=bool)
    hit[test_indices] = True
    if not np.all(hit):
        return False
    return True


def _check_all_smpls(all_smpls, n_obs, check_intersect=False):
    all_smpls_checked = list()
    for smpl in all_smpls:
        all_smpls_checked.append(_check_smpl_split(smpl, n_obs, check_intersect))
    return all_smpls_checked


def _check_smpl_split(smpl, n_obs, check_intersect=False):
    smpl_checked = list()
    for tpl in smpl:
        smpl_checked.append(_check_smpl_split_tpl(tpl, n_obs, check_intersect))
    return smpl_checked


def _check_smpl_split_tpl(tpl, n_obs, check_intersect=False):
    train_index = np.sort(np.array(tpl[0]))
    test_index = np.sort(np.array(tpl[1]))

    if len(train_index) == 0:
        raise ValueError("Invalid sample split. Train indices must not be empty.")
    if len(test_index) == 0:
        raise ValueError("Invalid sample split. Test indices must not be empty.")

    if not issubclass(train_index.dtype.type, np.integer):
        raise TypeError("Invalid sample split. Train indices must be of type integer.")
    if not issubclass(test_index.dtype.type, np.integer):
        raise TypeError("Invalid sample split. Test indices must be of type integer.")

    if check_intersect:
        if set(train_index) & set(test_index):
            raise ValueError("Invalid sample split. Intersection of train and test indices is not empty.")

    if len(np.unique(train_index)) != len(train_index):
        raise ValueError("Invalid sample split. Train indices contain non-unique entries.")
    if len(np.unique(test_index)) != len(test_index):
        raise ValueError("Invalid sample split. Test indices contain non-unique entries.")

    # we sort the indices above
    # if not np.all(np.diff(train_index) > 0):
    #     raise NotImplementedError('Invalid sample split. Only sorted train indices are supported.')
    # if not np.all(np.diff(test_index) > 0):
    #     raise NotImplementedError('Invalid sample split. Only sorted test indices are supported.')

    if not set(train_index).issubset(range(n_obs)):
        raise ValueError("Invalid sample split. Train indices must be in [0, n_obs).")
    if not set(test_index).issubset(range(n_obs)):
        raise ValueError("Invalid sample split. Test indices must be in [0, n_obs).")

    return train_index, test_index


def _check_finite_predictions(preds, learner, learner_name, smpls=None):
    if smpls is not None:
        indices = np.concatenate([test_index for _, test_index in smpls])
        check_preds = preds[indices]
    else:
        check_preds = preds
    if not np.all(np.isfinite(check_preds)):
        raise ValueError(f"Predictions from learner {str(learner)} for {learner_name} are not finite.")
    return


def _check_score(score, valid_score, allow_callable=True):
    if isinstance(score, str):
        if score not in valid_score:
            raise ValueError("Invalid score " + score + ". " + "Valid score " + " or ".join(valid_score) + ".")
    else:
        if allow_callable:
            if not callable(score):
                raise TypeError(f"score should be either a string or a callable. {str(score)} was passed.")
        else:
            raise TypeError(f"score should be a string. {str(score)} was passed.")
    return


def _check_trimming(trimming_rule, trimming_threshold):
    valid_trimming_rule = ["truncate"]
    if trimming_rule not in valid_trimming_rule:
        raise ValueError(
            "Invalid trimming_rule "
            + str(trimming_rule)
            + ". "
            + "Valid trimming_rule "
            + " or ".join(valid_trimming_rule)
            + "."
        )
    if not isinstance(trimming_threshold, float):
        raise TypeError("trimming_threshold has to be a float. " + f"Object of type {str(type(trimming_threshold))} passed.")
    if (trimming_threshold <= 0) | (trimming_threshold >= 0.5):
        raise ValueError(
            "Invalid trimming_threshold " + str(trimming_threshold) + ". " + "trimming_threshold has to be between 0 and 0.5."
        )
    return


def _check_zero_one_treatment(obj_dml):
    one_treat = obj_dml._dml_data.n_treat == 1
    binary_treat = type_of_target(obj_dml._dml_data.d) == "binary"
    zero_one_treat = np.all((np.power(obj_dml._dml_data.d, 2) - obj_dml._dml_data.d) == 0)
    if not (one_treat & binary_treat & zero_one_treat):
        raise ValueError(
            "Incompatible data. "
            f"To fit an {str(obj_dml.score)} model with DML "
            "exactly one binary variable with values 0 and 1 "
            "needs to be specified as treatment variable."
        )


def _check_treatment(treatment):
    if not isinstance(treatment, int):
        raise TypeError("Treatment indicator has to be an integer. " + f"Object of type {str(type(treatment))} passed.")

    if (treatment != 0) & (treatment != 1):
        raise ValueError("Treatment indicator has be either 0 or 1. " + f"Treatment indicator {str(treatment)} passed.")
    return


def _check_quantile(quantile):
    if not isinstance(quantile, float):
        raise TypeError("Quantile has to be a float. " + f"Object of type {str(type(quantile))} passed.")

    if (quantile <= 0) | (quantile >= 1):
        raise ValueError("Quantile has be between 0 or 1. " + f"Quantile {str(quantile)} passed.")
    return


def _check_contains_iv(obj_dml_data):
    if obj_dml_data.z_cols is not None:
        raise ValueError(
            "Incompatible data. " + " and ".join(obj_dml_data.z_cols) + " have been set as instrumental variable(s). "
            "To fit an local model see the documentation."
        )
    return


def _check_is_propensity(preds, learner, learner_name, smpls=None, eps=1e-12):
    if smpls is not None:
        check_preds = preds[np.concatenate([test_index for _, test_index in smpls])]
    else:
        check_preds = preds
    if any((check_preds < eps) | (check_preds > 1 - eps)):
        warnings.warn(
            f"Propensity predictions from learner {str(learner)} for {learner_name} are close to zero or one (eps={eps})."
        )
    return


def _check_binary_predictions(pred, learner, learner_name, variable_name):
    binary_preds = type_of_target(pred) == "binary"
    zero_one_preds = np.all((np.power(pred, 2) - pred) == 0)
    if binary_preds & zero_one_preds:
        raise ValueError(
            f"For the binary variable {variable_name}, "
            f"predictions obtained with the {learner_name} learner {str(learner)} are also "
            "observed to be binary with values 0 and 1. Make sure that for classifiers "
            "probabilities and not labels are predicted."
        )


def _check_benchmarks(benchmarks):
    if benchmarks is not None:
        if not isinstance(benchmarks, dict):
            raise TypeError(
                f"benchmarks has to be either None or a dictionary. {str(benchmarks)} of type {type(benchmarks)} was passed."
            )
        if not set(benchmarks.keys()) == {"cf_y", "cf_d", "name"}:
            raise ValueError(f"benchmarks has to be a dictionary with keys cf_y, cf_d and name. Got {str(benchmarks.keys())}.")

        value_lengths = [len(value) for value in benchmarks.values()]
        if not len(set(value_lengths)) == 1:
            raise ValueError(f"benchmarks has to be a dictionary with values of same length. Got {str(value_lengths)}.")
        for i in range(value_lengths[0]):
            for key in ["cf_y", "cf_d"]:
                _check_in_zero_one(benchmarks[key][i], f"benchmarks {key}", include_zero=True, include_one=False)
            if not isinstance(benchmarks["name"][i], str):
                raise TypeError(
                    "benchmarks name must be of string type. "
                    f"{str(benchmarks['name'][i])} of type {str(type(benchmarks['name'][i]))} was passed."
                )
    return


def _check_weights_array(weights, n_obs):
    if (weights.ndim != 1) or weights.shape[0] != n_obs:
        raise ValueError(f"weights must have shape ({n_obs},). weights of shape {weights.shape} was passed.")
    if not np.all(0 <= weights):
        raise ValueError("All weights values must be greater or equal 0.")
    if weights.sum() == 0:
        raise ValueError("At least one weight must be non-zero.")


def _check_weights_atte(weights):
    if not isinstance(weights, np.ndarray):
        raise TypeError(f"weights must be a numpy array for ATTE score. weights of type {str(type(weights))} was passed.")

    is_binary = np.all((np.power(weights, 2) - weights) == 0)
    if not is_binary:
        raise ValueError("weights must be binary for ATTE score.")


def _check_weights_dict(weights, score, n_obs, n_rep):
    if score != "ATE":
        raise ValueError(f"weights as a dictionary is only supported for ATE score, got '{score}'.")
    expected_keys = ["weights", "weights_bar"]
    if not set(weights.keys()) == set(expected_keys):
        raise ValueError(f"weights must have keys {expected_keys}. keys {str(weights.keys())} were passed.")

    if weights["weights"].shape != (n_obs,):
        raise ValueError(f"weights must have shape ({n_obs},). weights of shape {weights['weights'].shape} was passed.")
    # weights_bar must be 2D with n_obs rows; the n_rep column is validated later when n_rep is known
    if weights["weights_bar"].ndim != 2 or weights["weights_bar"].shape[0] != n_obs:
        raise ValueError(
            f"weights_bar must be a 2-dimensional array with {n_obs} rows. "
            f"weights_bar of shape {weights['weights_bar'].shape} was passed."
        )
    if n_rep is not None and weights["weights_bar"].shape[1] != n_rep:
        raise ValueError(
            f"weights_bar must have shape ({n_obs}, {n_rep}). "
            f"weights_bar of shape {weights['weights_bar'].shape} was passed."
        )
    if (not np.all(weights["weights"] >= 0)) or (not np.all(weights["weights_bar"] >= 0)):
        raise ValueError("All weights values must be greater or equal 0.")
    if (weights["weights"].sum() == 0) or (weights["weights_bar"].sum() == 0):
        raise ValueError("At least one weight must be non-zero.")


def _check_weights(weights, score, n_obs, n_rep: int | None = None):
    if weights is None:
        return

    if not isinstance(weights, (np.ndarray, dict)):
        raise TypeError(f"weights must be a numpy array or dictionary. weights of type {str(type(weights))} was passed.")

    if isinstance(weights, np.ndarray):
        _check_weights_array(weights, n_obs)

    if score == "ATTE":
        _check_weights_atte(weights)

    if isinstance(weights, dict):
        _check_weights_dict(weights, score, n_obs, n_rep)


def _check_external_predictions(external_predictions, valid_treatments, valid_learners, n_obs, n_rep):
    if external_predictions is not None:
        if not isinstance(external_predictions, dict):
            raise TypeError(
                "external_predictions must be a dictionary. "
                f"{str(external_predictions)} of type {str(type(external_predictions))} was passed."
            )

        supplied_treatments = list(external_predictions.keys())
        if not set(supplied_treatments).issubset(valid_treatments):
            raise ValueError(
                "Invalid external_predictions. "
                f"Invalid treatment variable in {str(supplied_treatments)}. "
                "Valid treatment variables " + " or ".join(valid_treatments) + "."
            )

        for treatment in supplied_treatments:
            if not isinstance(external_predictions[treatment], dict):
                raise TypeError(
                    "external_predictions must be a nested dictionary. "
                    f"For treatment {str(treatment)} a value of type "
                    f"{str(type(external_predictions[treatment]))} was passed."
                )

            supplied_learners = list(external_predictions[treatment].keys())
            if not set(supplied_learners).issubset(valid_learners):
                raise ValueError(
                    "Invalid external_predictions. "
                    f"Invalid nuisance learner for treatment {str(treatment)} in {str(supplied_learners)}. "
                    "Valid nuisance learners " + " or ".join(valid_learners) + "."
                )

            for learner in supplied_learners:
                if not isinstance(external_predictions[treatment][learner], np.ndarray):
                    raise TypeError(
                        "Invalid external_predictions. "
                        "The values of the nested list must be a numpy array. "
                        "Invalid predictions for treatment "
                        + str(treatment)
                        + " and learner "
                        + str(learner)
                        + ". "
                        + f"Object of type {str(type(external_predictions[treatment][learner]))} was passed."
                    )

                expected_shape = (n_obs, n_rep)
                if external_predictions[treatment][learner].shape != expected_shape:
                    raise ValueError(
                        "Invalid external_predictions. "
                        f"The supplied predictions have to be of shape {str(expected_shape)}. "
                        "Invalid predictions for treatment "
                        + str(treatment)
                        + " and learner "
                        + str(learner)
                        + ". "
                        + f"Predictions of shape {str(external_predictions[treatment][learner].shape)} passed."
                    )


def _check_bootstrap(method, n_rep_boot):
    if (not isinstance(method, str)) | (method not in ["Bayes", "normal", "wild"]):
        raise ValueError(f'Method must be "Bayes", "normal" or "wild". Got {str(method)}.')

    if not isinstance(n_rep_boot, int):
        raise TypeError(
            "The number of bootstrap replications must be of int type. "
            f"{str(n_rep_boot)} of type {str(type(n_rep_boot))} was passed."
        )
    if n_rep_boot < 1:
        raise ValueError(f"The number of bootstrap replications must be positive. {str(n_rep_boot)} was passed.")
    return


def _check_framework_compatibility(dml_framework_1, dml_framework_2, check_treatments=True):
    if not dml_framework_1.n_obs == dml_framework_2.n_obs:
        raise ValueError(
            "The number of observations in DoubleMLFrameworks must be the same. "
            f"Got {str(dml_framework_1.n_obs)} and {str(dml_framework_2.n_obs)}."
        )

    if not dml_framework_1.n_rep == dml_framework_2.n_rep:
        raise ValueError(
            "The number of replications in DoubleMLFrameworks must be the same. "
            f"Got {str(dml_framework_1.n_rep)} and {str(dml_framework_2.n_rep)}."
        )

    if check_treatments:
        if not dml_framework_1.n_thetas == dml_framework_2.n_thetas:
            raise ValueError(
                "The number of parameters theta in DoubleMLFrameworks must be the same. "
                f"Got {str(dml_framework_1.n_thetas)} and {str(dml_framework_2.n_thetas)}."
            )

    if dml_framework_1.is_cluster_data != dml_framework_2.is_cluster_data:
        raise ValueError(
            "The cluster structure in DoubleMLFrameworks must be the same. "
            f"Got {str(dml_framework_1.is_cluster_data)} and {str(dml_framework_2.is_cluster_data)}."
        )
    return


def _check_set(x):
    return {x} if x is not None else {}


def _check_resampling_specification(n_folds, n_rep):
    if not isinstance(n_folds, int):
        raise TypeError(f"The number of folds must be of int type. {str(n_folds)} of type {str(type(n_folds))} was passed.")
    if n_folds < 2:
        raise ValueError(f"The number of folds greater or equal to 2. {str(n_folds)} was passed.")

    if not isinstance(n_rep, int):
        raise TypeError(
            "The number of repetitions for the sample splitting must be of int type. "
            f"{str(n_rep)} of type {str(type(n_rep))} was passed."
        )
    if n_rep < 1:
        raise ValueError(f"The number of repetitions for the sample splitting has to be positive. {str(n_rep)} was passed.")
    return


def _check_cluster_partitions(smpls, values):
    test_indices = np.concatenate([test_index for test_index in smpls])
    if len(test_indices) != len(values):
        return False
    if np.any(np.sort(test_indices) != np.sort(values)):
        return False
    return True


def _check_cluster_sample_splitting(all_smpls_cluster, dml_data, n_rep, n_folds):
    if all_smpls_cluster is None:
        raise ValueError("For cluster data, all_smpls_cluster must be provided.")

    n_rep_cluster = len(all_smpls_cluster)
    if n_rep_cluster != n_rep:
        raise ValueError(
            "Invalid samples provided. Number of repetitions for all_smpls and all_smpls_cluster must be the same."
        )

    for i_rep in range(n_rep):
        n_folds_cluster = len(all_smpls_cluster[i_rep])
        if n_folds_cluster != n_folds:
            raise ValueError("Invalid samples provided. Number of folds for all_smpls and all_smpls_cluster must be the same.")
        for i_fold in range(n_folds):
            for i_cluster in range(dml_data.n_cluster_vars):
                this_cluster_var = dml_data.cluster_vars[:, i_cluster]
                clusters = np.unique(this_cluster_var)
                cluster_partition = [
                    all_smpls_cluster[i_rep][i_fold][0][i_cluster],
                    all_smpls_cluster[i_rep][i_fold][1][i_cluster],
                ]
                is_cluster_partition = _check_cluster_partitions(cluster_partition, clusters)
                if not is_cluster_partition:
                    raise ValueError("Invalid cluster partition provided. At least one inner list does not form a partition.")

    n_cluster_vars = dml_data.n_cluster_vars
    n_folds_per_cluster = int(round(n_folds ** (1.0 / n_cluster_vars)))
    if n_folds_per_cluster**n_cluster_vars != n_folds:
        raise ValueError(
            "Invalid cluster sample splitting. The number of folds must equal n_folds_per_cluster ** n_cluster_vars "
            f"(one common fold count per cluster variable). Got {n_folds} folds for {n_cluster_vars} cluster variables."
        )

    smpls_cluster = all_smpls_cluster
    return smpls_cluster, n_folds_per_cluster


def _check_sample_splitting(all_smpls, all_smpls_cluster, dml_data, is_cluster_data, n_obs=None):
    # default value for n_obs is None (different for e.g. DoubleMLPanelData)
    if n_obs is None:
        n_obs = dml_data.n_obs
    if isinstance(all_smpls, tuple):
        if not len(all_smpls) == 2:
            raise ValueError(
                "Invalid partition provided. Tuple for train_ind and test_ind must consist of exactly two elements."
            )
        all_smpls = _check_smpl_split_tpl(all_smpls, n_obs)
        if _check_is_partition([all_smpls], n_obs) & _check_is_partition([(all_smpls[1], all_smpls[0])], n_obs):
            n_rep = 1
            n_folds = 1
            smpls = [[all_smpls]]
        else:
            raise ValueError("Invalid partition provided. Tuple provided that doesn't form a partition.")
    else:
        if not isinstance(all_smpls, list):
            raise TypeError(
                f"all_smpls must be of list or tuple type. {str(all_smpls)} of type {str(type(all_smpls))} was passed."
            )
        all_tuple = all([isinstance(tpl, tuple) for tpl in all_smpls])
        if all_tuple:
            if not all([len(tpl) == 2 for tpl in all_smpls]):
                raise ValueError(
                    "Invalid partition provided. All tuples for train_ind and test_ind must consist of exactly two elements."
                )
            n_rep = 1
            all_smpls = _check_smpl_split(all_smpls, n_obs)
            if _check_is_partition(all_smpls, n_obs):
                if (len(all_smpls) == 1) & _check_is_partition([(all_smpls[0][1], all_smpls[0][0])], n_obs):
                    n_folds = 1
                    smpls = [all_smpls]
                else:
                    n_folds = len(all_smpls)
                    smpls = _check_all_smpls([all_smpls], n_obs, check_intersect=True)
            else:
                raise ValueError("Invalid partition provided. Tuples provided that don't form a partition.")
        else:
            all_list = all([isinstance(smpl, list) for smpl in all_smpls])
            if not all_list:
                raise ValueError(
                    "Invalid partition provided. "
                    "all_smpls is a list where neither all elements are tuples "
                    "nor all elements are lists."
                )
            all_tuple = all([all([isinstance(tpl, tuple) for tpl in smpl]) for smpl in all_smpls])
            if not all_tuple:
                raise TypeError("For repeated sample splitting all_smpls must be list of lists of tuples.")
            all_pairs = all([all([len(tpl) == 2 for tpl in smpl]) for smpl in all_smpls])
            if not all_pairs:
                raise ValueError(
                    "Invalid partition provided. All tuples for train_ind and test_ind must consist of exactly two elements."
                )
            n_folds_each_smpl = np.array([len(smpl) for smpl in all_smpls])
            if not np.all(n_folds_each_smpl == n_folds_each_smpl[0]):
                raise ValueError("Invalid partition provided. Different number of folds for repeated sample splitting.")
            all_smpls = _check_all_smpls(all_smpls, n_obs)
            smpls_are_partitions = [_check_is_partition(smpl, n_obs) for smpl in all_smpls]

            if all(smpls_are_partitions):
                n_rep = len(all_smpls)
                n_folds = int(n_folds_each_smpl[0])
                smpls = _check_all_smpls(all_smpls, n_obs, check_intersect=True)
            else:
                raise ValueError("Invalid partition provided. At least one inner list does not form a partition.")

    if is_cluster_data:
        smpls_cluster, n_folds_per_cluster = _check_cluster_sample_splitting(all_smpls_cluster, dml_data, n_rep, n_folds)
    else:
        smpls_cluster = None
        n_folds_per_cluster = None

    return smpls, smpls_cluster, n_rep, n_folds, n_folds_per_cluster


def _check_learner(learner, learner_name, regressor=True, classifier=True):
    """
    Validate that a learner has the required interface for DoubleML estimation.

    Parameters
    ----------
    learner : object
        The learner to validate.
    learner_name : str
        Name of the learner (for error messages).
    regressor : bool
        Whether regressors are accepted. Default is ``True``.
    classifier : bool
        Whether classifiers are accepted. Default is ``True``.

    Returns
    -------
    bool
        ``True`` if the learner is a classifier, ``False`` otherwise.

    Raises
    ------
    TypeError
        If the learner is a class instead of an instance, or lacks
        required methods (fit, set_params, get_params, predict/predict_proba).

    """
    err_msg_prefix = f"Invalid learner provided for {learner_name}: "
    warn_msg_prefix = f"Learner provided for {learner_name} is probably invalid: "

    if not (regressor or classifier):
        raise ValueError("At least one of regressor or classifier must be True.")

    if isinstance(learner, type):
        raise TypeError(err_msg_prefix + "provide an instance of a learner instead of a class.")

    if not hasattr(learner, "fit"):
        raise TypeError(err_msg_prefix + f"{str(learner)} has no method .fit().")
    if not hasattr(learner, "set_params"):
        raise TypeError(err_msg_prefix + f"{str(learner)} has no method .set_params().")
    if not hasattr(learner, "get_params"):
        raise TypeError(err_msg_prefix + f"{str(learner)} has no method .get_params().")

    if regressor & classifier:
        if is_classifier(learner):
            learner_is_classifier = True
        elif is_regressor(learner):
            learner_is_classifier = False
        else:
            warnings.warn(
                warn_msg_prefix
                + f"{str(learner)} is (probably) neither a regressor nor a classifier. "
                + "Method predict is used for prediction."
            )
            learner_is_classifier = False
    elif classifier:
        if not is_classifier(learner):
            warnings.warn(warn_msg_prefix + f"{str(learner)} is (probably) no classifier.")
        learner_is_classifier = True
    else:
        if not is_regressor(learner):
            warnings.warn(warn_msg_prefix + f"{str(learner)} is (probably) no regressor.")
        learner_is_classifier = False

    # check existence of the prediction method
    if learner_is_classifier:
        if not hasattr(learner, "predict_proba"):
            raise TypeError(err_msg_prefix + f"{str(learner)} has no method .predict_proba().")
    else:
        if not hasattr(learner, "predict"):
            raise TypeError(err_msg_prefix + f"{str(learner)} has no method .predict().")

    return learner_is_classifier


def _wrapped_predictors(learner: Any) -> Iterator[Any]:
    """Yield the regressors and classifiers among a meta-estimator's parameters (incl. ``(name, est, ...)`` lists)."""
    for value in learner.get_params(deep=False).values():
        for item in value if isinstance(value, list) else [value]:
            est = item[1] if isinstance(item, tuple) and len(item) > 1 else item
            if hasattr(est, "fit") and (is_regressor(est) or is_classifier(est)):
                yield est


def _sample_weight_issue(learner: Any) -> str | None:
    """
    Check whether ``learner.fit(X, y, sample_weight=w)`` is supported, without fitting the learner.

    Parameters
    ----------
    learner : estimator
        A scikit-learn compatible learner (possibly a meta-estimator).

    Returns
    -------
    str or None
        ``None`` if sample weights are supported; otherwise the reason why not.

    Notes
    -----
    A learner with an explicit ``sample_weight`` argument is trusted to handle the weights itself (e.g.
    ``BaggingRegressor``). A learner that only accepts ``**fit_params`` forwards them to its wrapped regressors or
    classifiers (e.g. ``StackingRegressor``, ``GridSearchCV``), which are then checked recursively. With metadata
    routing enabled, scikit-learn validates the requests of a meta-estimator's direct children.
    """
    routing_enabled = get_config()["enable_metadata_routing"]
    if isinstance(learner, Pipeline) and not routing_enabled:
        return _PIPELINE_SAMPLE_WEIGHT_HINT
    if routing_enabled and isinstance(get_routing_for_object(learner), MetadataRouter):
        try:
            process_routing(learner, "fit", sample_weight=np.ones(1))
        except (TypeError, UnsetMetadataPassedError) as e:
            return f"Metadata routing: {e}"
    if has_fit_parameter(learner, "sample_weight"):
        return None
    fit_params = inspect.signature(learner.fit).parameters.values()
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in fit_params):
        return f"{type(learner).__name__}.fit() has no sample_weight argument."
    for wrapped in _wrapped_predictors(learner):
        issue = _sample_weight_issue(wrapped)
        if issue is not None:
            return f"The wrapped learner {str(wrapped)} does not support sample weights. {issue}"
    return None


def _check_supports_sample_weights(learner: Any, learner_name: str) -> None:
    issue = _sample_weight_issue(learner)
    if issue is not None:
        raise ValueError(
            f"The {learner_name} learner {str(learner)} does not support sample weights. {issue} "
            "Please choose a learner that supports sample weights."
        )
