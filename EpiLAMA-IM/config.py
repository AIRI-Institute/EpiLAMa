from lightautoml.ml_algo.tuning.base import Choice

overfitting_control_params = {
    "cb_params": {
        'default_params': {
            'task_type': 'CPU',
            'learning_rate': 0.005,
            'num_trees': 3500,
            'max_depth': 6,
            'l2_leaf_reg': 5.0,
            'random_strength': 2.0,
            'subsample': 0.6,
            'colsample_bylevel': 0.3,
            'min_data_in_leaf': 100,
            'od_type': 'Iter', #'early_stopping_rounds': 50,
            'od_wait': 30, #'early_stopping_rounds': 50,
            'verbose': True,
        },
        'optimization_search_space': {
            'max_depth': Choice(options=[4, 5, 6]),
            'subsample': Choice(options=[0.2, 0.4, 0.6, 0.8]),
            'colsample_bylevel': Choice(options=[0.2, 0.4, 0.6]),
            'l2_leaf_reg': Choice(options=[2.0, 5.0, 10.0, 20.0, 50.0]),
            'min_data_in_leaf': Choice(options=[50, 100]),
            'random_strength': Choice(options=[2.0, 5.0]),
        },
        'freeze_defaults': True,
    },
    "lgb_params": {
        'default_params': {
            'num_leaves': 32,
            'feature_fraction': 0.2,
            'learning_rate': 0.03,
            'reg_lambda': 5.0,
            'min_data_in_leaf': 100,
        },
        'optimization_search_space': {
            'num_leaves': Choice(options=[8, 16, 24, 32]),
            'feature_fraction': Choice(options=[0.2, 0.4, 0.6]),
            'reg_alpha': Choice(options=[1.0, 5.0, 10.0]),
            'reg_lambda': Choice(options=[5.0, 10.0, 20.0, 50.0]),
            'min_data_in_leaf': Choice(options=[100, 200]),
            'max_depth': Choice(options=[4, 5, 6]),
        },
        'freeze_defaults': True,
    }
}