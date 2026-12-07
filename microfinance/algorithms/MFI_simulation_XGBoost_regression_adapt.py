# general data processing libraries
import numpy as np
import math
from copy import deepcopy

# library for Random Forest
from xgboost import XGBRegressor



########## calculate rewards, acceptance, and default ##########

def R_A_def(N, A, status, amounts, rates, e, ngroup):
    
    # calculate rewards
    R = np.zeros([N,1])
    R[(A & status)] = amounts[A & status] * (rates[A & status] + e)
    R[A & ~status] = amounts[A & ~status] * (-1 + e)
    
    # calculate acceptance probability
    numA = sum(A) # number of acceptance

    # calculate default probability
    default_num = sum(A & ~status)

    # group reward
    R = R * ngroup
    
    return R, numA, default_num



########## running simulation ##########

def simulation(case_option, fairness, train_lim, \
               loan_data, israndom, isgroup, seed):
    
    
    if not israndom: # if want to set randomness seed for result reproduction
        np.random.seed(seed)
        
    
    ##### initialization #####
    
    Nt = np.zeros([case_option['t'],1]) # list to store applicants number

    # build gradient boost model
    loan_mdl_XGBoost = XGBRegressor(device='gpu', \
                objective='reg:squarederror', \
                n_estimators=250, learning_rate=0.1, \
                max_depth=1, gamma=0, min_child_weight=1e-2, subsample=1, \
                reg_lambda=1, reg_alpha= 0, tree_method='auto', \
                scale_pos_weight=1, max_leaves=0, max_bin=200)
    # loan_mdl_XGBoost = XGBRegressor()

    # picking data for initial training
    frac_p_train = 1
    while (frac_p_train >= 1) or (frac_p_train <= 0):
        s_id = np.random.randint(\
             low = 0, high = len(loan_data['status']), \
             size = [1,case_option['Nlim'][1]*10])
        features = deepcopy(loan_data['features'][s_id,:])[0,:,:]
        amounts = deepcopy(loan_data['amount'][s_id,:])[0,:,:]
        rates = deepcopy(loan_data['rate'][s_id,:])[0,:,:]
        status = deepcopy(loan_data['status'][s_id,:])[0,:,:]
        s_train = np.c_[amounts, rates, features] # combine information
        p_train_reg = np.zeros([case_option['Nlim'][1]*10,1])
        p_train_reg[~(status)] = (-1 + case_option['e']) * amounts[~(status)]
        p_train_reg[status] = \
                        amounts[status] * (rates[status] + case_option['e'])
        p_train_bin = status[:,0].astype(int)
        frac_p_train = sum(p_train_bin)/len(p_train_bin)
    p_train = np.zeros([case_option['Nlim'][1]*10,1])
    p_train[~(status)] = (-1 + case_option['e']) * amounts[~(status)]
    p_train[status] = amounts[status] * (rates[status] + case_option['e'])
    
    # initiate average cumulative rewards
    R_prfct_cum = np.zeros([case_option['t'],1])
    R_XGBoost_cum = np.zeros([case_option['t'],1])
    
    # initiante acceptance ratio
    numA_prfct = np.zeros([case_option['t'],1])
    numA_XGBoost = np.zeros([case_option['t'],1])
    ratioAs_prfct = np.zeros([case_option['t'],1])
    ratioAs_XGBoost = np.zeros([case_option['t'],1])
    
    # initiate default probability
    default_prob_prfct = np.zeros([case_option['t'],1])
    default_num_XGBoost = np.zeros([case_option['t'],1])
    default_prob_XGBoost = np.zeros([case_option['t'],1])
    
    # initiate decision history
    A_hist_prfct = []
    A_hist_XGBoost = []
    
    # Initialize the online CUSUM processor
    threshold = 0.5
    drift = 0.5
    n_min_check = 10
    mean_buffer = []
    
    # initiate biased acceptance ratios
    ratio2A_XGBoost = np.zeros([case_option['t'],2])
    
    
    ##### simulation iterations #####
    
    for t_idx in range(case_option['t']):
        
        
        ### preprocess data ###
        
        # generate applicants number & info
        N = np.random.randint(\
            low = case_option['Nlim'][0], high = case_option['Nlim'][1]+1)
        Nt[t_idx] = deepcopy(N); sum_Nt = sum(Nt)
        nempty = math.ceil(case_option['r_empty']*N*(case_option['ninfo']-2))
    
        # picking data
        if t_idx < 200:
            s_id = np.random.randint(\
                 low = 0, \
                 high = int(len(loan_data['status'])/2), size = [1,N])
        else:
            s_id = np.random.randint(\
                 low = int(len(loan_data['status'])/2) + 1, \
                 high = len(loan_data['status']), size = [1,N])
        # s_id = np.random.randint(\
        #      low = 0, high = len(loan_data['status']), size = [1,N])
        features = deepcopy(loan_data['features'][s_id,:])[0,:,:]
        amounts = deepcopy(loan_data['amount'][s_id,:])[0,:,:]
        rates = deepcopy(loan_data['rate'][s_id,:])[0,:,:]
        status = deepcopy(loan_data['status'][s_id,:])[0,:,:]
        
        # assign group size
        if isgroup:
            ngroup = ((features[:,0] * 4).astype(int))[:,None]
            # s(:,1) = (4/max(s_data(:,1))).*ngroup
        else:
            ngroup = np.ones([len(s_id[0,:]),1])
        
        # assign empty
        empty_idx = np.random.randint(\
            low = 0, high = features.size, size = [1,int(nempty)])
        empty_idx_mask = np.zeros(features.size)
        empty_idx_mask[empty_idx] = 1
        empty_idx_mask = \
            np.reshape(empty_idx_mask.astype(bool), features.shape)
        features[empty_idx_mask] = np.nan
    
        # keep amount and rate information
        s = np.c_[amounts, rates, features]
        
        # # dealing with empty information inderectly
        # for feature_idx in range(case_option['ninfo']):
        #     s_temp = deepcopy(s[:,feature_idx])
        #     s_temp[np.isnan(s_temp)] = np.nanmean(s_temp)
        #     s[:,feature_idx] = deepcopy(s_temp)
        # s[np.isnan(s)] = 0
        
        # get applications with biased attribute
        s01 = [s[:,fairness['feature_id']+2] == fairness['attributes'][0], \
               s[:,fairness['feature_id']+2] == fairness['attributes'][1]]
        
        ### perfect decision ###
    
        # calculate rewards
        R_prfct = np.zeros([N,1]);
        R_prfct[status] = amounts[status] * \
            (rates[status] + case_option['e'])
        
        # calculate acceptance probability
        numA_prfct[t_idx] = (R_prfct>0).sum() # number of acceptance
        ratioAs_prfct[t_idx] = sum(numA_prfct)/sum_Nt # acceptance ratio
        
        # default probability is always 0 for perfect scenario
        
        # group reward
        R_prfct = R_prfct * ngroup
        
        # store decision history
        A_hist_prfct = np.append(A_hist_prfct, status)
        
        
        ##### other approach #####
        
        # train model
        loan_mdl_XGBoost.fit(s_train, p_train)
        
        # decide acceptance limit
        # accpt_lim = 0
        step_size = 1e-3 # 10**(-t_idx)
        if t_idx == 0:
            accpt_lim = 0
        elif t_idx == 1:
            # accpt_lim_prev = deepcopy(accpt_lim)
            accpt_lim += step_size * R_XGBoost_cum[t_idx-1]
        else:
            accpt_lim += step_size * \
                (R_XGBoost_cum[t_idx-1] - R_XGBoost_cum[t_idx-2])
            # accpt_lim_prev_2 = deepcopy(accpt_lim_prev)
            # accpt_lim_prev = deepcopy(accpt_lim)
            # if not((accpt_lim_prev - accpt_lim_prev_2) == 0.0):
            #     accpt_lim += step_size * \
            #         ((R_XGBoost_cum[t_idx-1] - R_XGBoost_cum[t_idx-2]) / \
            #         (accpt_lim_prev - accpt_lim_prev_2))
        
        # making decision
        A_XGBoost = (loan_mdl_XGBoost.predict(s)[:,None] > accpt_lim)
        
        # store decision history
        A_hist_XGBoost = np.append(A_hist_XGBoost, A_XGBoost)
        
        # get reward, number of acceptance, and number of defaults
        R_XGBoost, numA_XGBoost[t_idx], default_num_XGBoost[t_idx] = \
            R_A_def(N, A_XGBoost, status, amounts, rates, \
            case_option['e'], ngroup)
        
        # calculate acceptance probability
        ratioAs_XGBoost[t_idx] = sum(numA_XGBoost)/sum_Nt # acceptance ratio
        
        # get biased acceptance ratios
        A01_XGBoost = [A_XGBoost & s01[0][:,None], \
                        A_XGBoost & s01[1][:,None]]
        ratio2A_XGBoost[t_idx,:] = (np.sum(A01_XGBoost, axis=1) / \
                                     np.sum(s01, axis=1)[:,None]).reshape(1,2)

        # calculate default probability
        default_prob_XGBoost[t_idx] = sum(default_num_XGBoost) / \
            sum(numA_XGBoost)
        
        # store data for next interpolation of MLP
        s_train = np.append(s_train, \
                                 s[A_XGBoost[:,0]], axis=0)
        acptd_status = status[A_XGBoost[:,0]] # status of accepted application
        acptd_amounts = amounts[A_XGBoost[:,0]] # loan amount of the accepted
        acptd_rates = rates[A_XGBoost[:,0]] # loan rates of the accepted
        p_to_add = np.zeros([len(acptd_status),1])
        p_to_add[~(acptd_status)] = (-1 + case_option['e']) * \
            acptd_amounts[~(acptd_status)]
        p_to_add[acptd_status] = acptd_amounts[acptd_status] * \
            (acptd_rates[acptd_status] + case_option['e'])
        # penalty for fairness
        match fairness['type']:
            case 2:
                if (ratio2A_XGBoost[t_idx,0] < fairness['target_ratio']):
                    s010 = s01[0][A_XGBoost[:,0]]
                    p_to_add[s010] = p_to_add[s010] + \
                        (fairness['factor'] * acptd_amounts[s010])
                if (ratio2A_XGBoost[t_idx,1] < fairness['target_ratio']):
                    s011 = s01[1][A_XGBoost[:,0]]
                    p_to_add[s011] = p_to_add[s011] + \
                        (fairness['factor'] * acptd_amounts[s011])
            case 3:
                if not(ratio2A_XGBoost[t_idx,0] == ratio2A_XGBoost[t_idx,1]):
                    p_to_add[acptd_status] = p_to_add[acptd_status] - \
                        (fairness['factor'] * acptd_amounts[acptd_status])
        # store data with penalty
        p_train = np.append(p_train, \
                                 p_to_add, axis=0)
        if (len(p_train) > train_lim):
            s_train = s_train[-train_lim:,:]
            p_train = p_train[-train_lim:]
        
        # checking if there is changes
        mean_buffer.append(R_XGBoost_cum[max(0,t_idx-2)]) # store data
        if len(mean_buffer) > n_min_check: # check when there is enough
            current_mean = np.mean(mean_buffer)
            s_neg = max(0, (current_mean - R_XGBoost_cum[t_idx-1] - drift))
            if s_neg > threshold: # detect changes
                s_train = s_train[-10:,:]
                p_train = p_train[-10:]
                mean_buffer = [] # restart stored data
        
        
        ### cumulative rewards over time ###
    
        R_prfct_cum[t_idx] = sum(R_prfct)
        R_XGBoost_cum[t_idx] = sum(R_XGBoost)
        print(t_idx)
    
    
    ##### compile output #####

    # compile cumulative rewards
    R_cum = {} # initiate dictionary for cumulative reward
    R_cum['perfect'] = R_prfct_cum
    R_cum['XGBoost'] = R_XGBoost_cum
    
    # compile acceptance ratio
    acceptance = {} # initiate dictionary for acceptance ratio
    acceptance['perfect'] = ratioAs_prfct
    acceptance['XGBoost'] = ratioAs_XGBoost
    acceptance['bias'] = {}
    acceptance['bias']['XGBoost'] = ratio2A_XGBoost
    
    # compile default probability
    default = {} # initiate dictionary for default probability
    default['perfect']= default_prob_prfct
    default['XGBoost'] = default_prob_XGBoost
    
    # compile parameters
    parameters = {} # initiate dictionary for parameters
    parameters['XGBoost'] = loan_mdl_XGBoost # method parameters
    
    # compile decision history
    decision = {}
    decision['actual'] = A_hist_prfct
    decision['XGBoost'] = A_hist_XGBoost
    
    
    
    ##### return results #####
    
    return (R_cum,acceptance,default,parameters,decision)



