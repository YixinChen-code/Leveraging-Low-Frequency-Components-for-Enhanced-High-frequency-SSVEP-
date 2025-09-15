clear;
clc;
dataset=2;
if dataset==1
    num_of_subj = 12;%被试个数
    Fs = 250;%这里的采样率是下采样之后的250HZ
    latencyDelay = 0.14*Fs;
    num_of_trials=2; 
    Na=4;                               %随机取的低频信号的个数
    Nb=8;
    num_of_harmonics=2;                 % for all cca-based methods，应该是谐波数量
    num_of_subbands= 2;                  % for all cca-based methods，应该是子带数量
    TRCAwithRef=1;                      % For TRCA-R (1: with Ref., 0: without Ref.)
    flag=0;                             %不理解为什么在高频内使用归一化结果不好。                               

    num_of_wn=4;                        % for TDCA 
    num_of_k=9;                         % for TDCA 子空间个数
    num_of_delay=10;                     % for TDCA

    min_length=0.7;
    delta_t=0.1;
    max_length=1.5;                     % [min_length:delta_t:max_length]
    TW=min_length:delta_t:max_length;  %划分短时间窗口长度：1s--5s
    average_subject_accuracy = zeros(length(TW),20);
    average_subject_ITR = zeros(length(TW),20);

    %%%%%%%%%%%%%%%% time-window length (min_length:delta_t:max_length)
    % 8  10 12 14 16 18 20 22 24 26 28 30 32 34 36 38 40 42 44 46 54 56 58 60
    % 1  2  3  4  5  6  7  8  9  10 11 12 13 14 15 16 17 18 19 20 21 22 23 24

    Freq1 = [   3  4  5  6  7    ];%中低频数字
    Freq11 = [ 12 14 16 18 20   ];%中低频对应频率       
    Freq2 = [   9  11 13 15 17   ];%高频数字
    Freq22 = [ 24 28 32 36 40   ];%高频对应频率

    % Freq1 = [   5  6  7  8 11 12 ];%中低频数字
    % Freq11 = [ 16 18 20 22 28 30 ];%中低频对应频率       
    % Freq2 = [  13 15 17 19 22 24 ];%高频数字
    % Freq22 = [ 32 36 40 44 56 60 ];%高频对应频率

    pha_val=[0 0.5 1 1.5 0]*pi;

      
    frequency=[Freq1;Freq2];
    category=length(Freq2);%ITR分类数量
    ch_used=[13 14 15 16 17 18 19 20]; % POZ通道为56index  PZ,P3,P7,O1,0Z,02,P4,P8
    Nchannel=length(ch_used);
    %%%%%%%%%
    %思路如下：首先在训练阶段，得到低频子频信号，然后在线实验中针对得到的高频信号，
    % 分别加入训练的基频信号，将其中相关性最高的定义为与倍频相关的信号作为识别
    
    %notch
    Fo = 50;
    QQ = 35;
    BW = (Fo/(Fs/2))/QQ;

    [notchB,notchA] = iircomb(Fs/Fo,BW,'notch');

    seed = RandStream('mt19937ar','Seed','shuffle');
    fb_coefs = [1:num_of_subbands].^(-1.25)+0.25;
    FB_coef=fb_coefs'*ones(1,length(Freq2));
    
    for sn=1:num_of_subj   %被试遍历
        fprintf('SN= %f \n',sn);
        Fs=250;
        %% 获取第sn个被试处理好的数据,从处理好储存的位置中直接提取
        str =  'E:\Article_Reproduction\SSVEP\myself_transfer\data\Low_high_fre_SSVEp_stimuli_database\';
        str = strcat(str,'S',num2str(sn),'.mat\');
        subject_data = load(str);
        data = subject_data.eeg;

        original_sampling_rate = 500;
        target_sampling_rate = 250;

        % 计算降采样的抽样因子
        downsampling_factor = original_sampling_rate / target_sampling_rate;

        % 初始化降采样后的数据矩阵
        downsampled_eeg_data = zeros(size(data, 1), floor(size(data, 2) / downsampling_factor)+1, size(data, 3), size(data, 4));

        % 对每个通道的数据进行降采样
        for channel = 1:size(data, 1)
            for stim = 1:size(data, 3)
                for trial = 1:size(data, 4)
                    % 使用MATLAB的resample函数进行降采样
                    downsampled_eeg_data(channel, :, stim, trial) = resample(squeeze(data(channel, :, stim, trial)), 1, downsampling_factor);
                end
            end
        end


        eeg1=downsampled_eeg_data(ch_used,0.5*Fs+latencyDelay+1:floor(latencyDelay)+3.5*Fs,frequency(1,:),:);%取低频数据
        eeg2=downsampled_eeg_data(ch_used,0.5*Fs+latencyDelay+1:floor(latencyDelay)+3.5*Fs,frequency(2,:),:);%取高频数据
        [d2,d3,d4,d5]=size(eeg1);%d1深度，d2通道数，d3采样点，d4频率数，d5,trials数  
    
         for i=1:1:d4           %刺激
             for sub_band=1:num_of_subbands
                %% 切比雪夫滤波器参数
                % Chebyshev Type I filter design（8-90HZ带通滤波）
                 Wp1 = [(sub_band*Freq22(i))/(Fs/2) 90/(Fs/2)];  %指定了带通滤波器的通带边界频率范围，单位为 Hz。Fs/2 表示 Nyquist 频率，即采样频率的一半。
                 Ws1 = [(sub_band*Freq22(i)-2)/(Fs/2) 100/(Fs/2)];   %指定了带通滤波器的阻带边界频率范围，单位为 Hz。这里的 (8*k-2) 和 100 是经验性的选择，可以根据具体需求进行调整。
                %Wp1 = [(sub_band*20)/(Fs/2) 90/(Fs/2)];  %指定了带通滤波器的通带边界频率范围，单位为 Hz。Fs/2 表示 Nyquist 频率，即采样频率的一半。
                %Ws1 = [(sub_band*20-2)/(Fs/2) 100/(Fs/2)];   %指定了带通滤波器的阻带边界频率范围，单位为 Hz。这里的 (8*k-2) 和 100 是经验性的选择，可以根据具体需求进行调整。
                % 
    
                [N,Wn] = cheb1ord(Wp1,Ws1,3,40);  %使用切比雪夫 Type I 方法设计滤波器的阶数 N 和归一化截止频率 Wn。参数 3 表示滤波器的通带波纹为 3 dB，参数 40 表示阻带衰减为 40 dB。
                [bpB1,bpA1] = cheby1(N,0.5,Wn);
        
                for j=1:1:d5        %trials 
                    y1=reshape(eeg1(:,:,i,j),d2,d3);
                    y1 = filtfilt(notchB, notchA, y1.'); %notch
                    y1 = y1.';
                    y2=reshape(eeg2(:,:,i,j),d2,d3);     
                    y2 = filtfilt(notchB, notchA, y2.'); %notch
                    y2 = y2.';
                    for ch_no=1:d2  %通道
                        tmp1=filtfilt(bpB1,bpA1,y1(ch_no,:));
                        tmp2=filtfilt(bpB1,bpA1,y2(ch_no,:));
                        % y_sb_1 = resample(tmp1,1000,Fs);
                        % y_sb_2 = resample(tmp2,1000,Fs);
                        % y_sb1(ch_no,:) = y_sb_1;
                        % y_sb2(ch_no,:) = y_sb_2;
    
                        y_sb1(ch_no,:) = tmp1;
                        y_sb2(ch_no,:) = tmp2;
                        %原来eeg留下了535个采样点，每个子带都把第一个0.14秒数据剔除掉，因此保留了1250点
                    end
                    subband_signal(sub_band).SSVEPdata1(:,:,j,i)=reshape(y_sb1,d2,length(y_sb1),1,1);
                    subband_signal(sub_band).SSVEPdata2(:,:,j,i)=reshape(y_sb2,d2,length(y_sb2),1,1);
    
                end
             end
         end
         % Fs=1000;
         n_correct=zeros(length(TW),20); % Count how many correct detection 9代表9种方法，但是这里我们只用了CCA所以是为了储存其他方法
         TW=min_length:delta_t:max_length; %划分短时间窗口长度：0.2s-2s
         TW_p=round(TW*Fs);% 转化为样本点数
         
         for tw_length=1:length(TW)
             clear Xa Xa_train0 Xa_train1 Xa_train2 consruct_source_signal noise
             fprintf('Testing TW %fs \n',TW(tw_length));
             sig_len=TW_p(tw_length);% 时间窗的长度就是当前数据的长度
             
             seq_0=zeros(d5,num_of_trials);
             for run=1:d5 %这里要好好理解，这里是要将所有情况都考虑到，所以称为轮数。
                %这里去考虑 如果是单trials，则每轮就是每个trials 如果是d2-1trials 则直接每轮就是不用当前trials
                %其余情况提供随机数来生成训练矩阵和测试矩阵
                if (num_of_trials==1)
                    seq1=run;
                elseif (num_of_trials==d5-1)
                    seq1=[1:d5];
                    seq1(run)=[];
                else
                    % leave-one-run-out cross-validation
                    % Randomly select the trials for training
                    isOK=0;
                    while (isOK==0)
                        seq0=randperm(seed,d5);
                        seq1=seq0(1:num_of_trials);
                        seq1=sort(seq1);
                        if isempty(find(sum((seq1'*ones(1,d5)-seq_0').^2)==0))
                            isOK=1;
                        end
                    end
                end
                idx_traindata=seq1; % index of the training trials
                idx_testdata=1:d5; 
                idx_testdata(seq1)=[];% index of the testing trials

                seq_2=zeros(d5,Nb);
                if (Nb==1)
                    seq2=run;
                elseif (Nb==d5-1)
                    seq2=[1:d5];
                    seq2(run)=[];
                else
                    isOK=0;
                    while (isOK==0)
                        seq0=randperm(seed,d5);
                        seq2=seq0(1:Nb);
                        seq2=sort(seq2);
                        if isempty(find(sum((seq2'*ones(1,d5)-seq_2').^2)==0))
                            isOK=1;
                        end
                    end
                end
                idx_slectdata=seq2; % index of the 低频 slect trials

    
                %没考虑随机取的问题，只是试验一下
                %Na取4,只用前8个trials实验一下，12 23 34 45 56 67  
                % Alternating Least Square (Find the impulse response and the spatial filter
                % simultaneously

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%   My_self    
                %有个问题，要不要取当前数据长度？还是等最后
                for sub_band=1:num_of_subbands 
                    n_ch=d2;
                    Wz=[];
                    for jj=1:length(Freq2)
                        SSVEPdata3(:,1:1:sig_len+num_of_delay-1,:,jj)=mean(subband_signal(sub_band).SSVEPdata2(:,1:sig_len+num_of_delay-1,idx_traindata,jj),3);
                        X_tem=reshape(SSVEPdata3(:,1:sig_len+num_of_delay-1,:,jj),d2,[]);
                        if flag==1
                            X_tem=X_tem-mean(X_tem,2)*ones(1,length(X_tem));
                            X_tem=X_tem./(std(X_tem')'*ones(1,length(X_tem)));
                        end

                        for num_na=1:Na
                            X_M=reshape(mean(subband_signal(sub_band).SSVEPdata1(:,1:sig_len+num_of_delay-1,idx_slectdata(num_na:Nb),jj),3),d2,[]);%取jj刺激的第num_na个低频数据
                            if flag==1
                                X_M=X_M-mean(X_M,2)*ones(1,length(X_M));
                                X_M=X_M./(std(X_M')'*ones(1,length(X_M)));
                            end

                            w0_old=randn(n_ch,n_ch);%n_ch是通道数，这里随机生成W
                            e_old=norm(X_tem - w0_old * X_M);%根据当前的W最小二乘的差
                            w0_new = X_tem * X_M' * inv(X_M * X_M');%近似解
                            e_new=norm(X_tem - w0_new * X_M);%根据当前的W最小二乘的差
                            SSVEPdata5(:,1:sig_len+num_of_delay-1,num_na,jj)=w0_new * X_M;%9*50  1:sig_len+num_of_delay-1
                        end
                        %这里已经生成了对齐后的4个新数据了，下一步就是利用新数据去训练W空间滤波器
                        subband_signal(sub_band).SSVEPdata6(:,1:sig_len+num_of_delay-1,:,jj) = cat(3, subband_signal(sub_band).SSVEPdata2(:,1:sig_len+num_of_delay-1,idx_traindata,jj), SSVEPdata5(:,1:sig_len+num_of_delay-1,:,jj));
                    end
                end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%   TRCA    
                for sub_band=1:num_of_subbands
                    Wz=[];
                    for jj=1:length(Freq2)
                        trca_X2=[];
                        trca_X1=zeros(d2,sig_len);%通道数*数据长度
                        for tr=1:num_of_trials
                            X0=reshape(subband_signal(sub_band).SSVEPdata2(:,1:sig_len,idx_traindata(tr),jj),d2,sig_len);
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,length(X0));
                                X0=X0./(std(X0')'*ones(1,length(X0)));
                            end
                            trca_X1=trca_X1+X0;
                            trca_X2=[trca_X2;X0'];
                        end
                        S=trca_X1*trca_X1'-trca_X2'*trca_X2;
                        Q=trca_X2'*trca_X2;
                        [eig_v1,eig_d1]=eig(Q\S);
                        [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                        eig_vec=eig_v1(:,sort_idx);
                        Wz=[Wz eig_vec(:,1)];
                    end
                    subband_signal(sub_band).Wx0_eTRCA=Wz;
                end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%    My_self_TRCA       
                %有个问题，要不要取当前数据长度？还是等最后
                for sub_band=1:num_of_subbands 
                    Wz=[];
                    for jj=1:length(Freq2)
                        trca_X2=[];
                        trca_X1=zeros(d2,sig_len);%通道数*数据长度
                        for tr=1:(num_of_trials+Na)
                            X0=reshape(subband_signal(sub_band).SSVEPdata6(:,1:sig_len,tr,jj),d2,sig_len);
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,length(X0));
                                X0=X0./(std(X0')'*ones(1,length(X0)));
                            end
                            trca_X1=trca_X1+X0;
                            trca_X2=[trca_X2;X0'];
                        end
                        S=trca_X1*trca_X1'-trca_X2'*trca_X2;
                        Q=trca_X2'*trca_X2;
                        [eig_v1,eig_d1]=eig(Q\S);
                        [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                        eig_vec=eig_v1(:,sort_idx);
                        Wz=[Wz eig_vec(:,1)];
                    end
                    subband_signal(sub_band).Wx1_eTRCA=Wz;%增加基频信号后的TRCA空间滤波器
                end

%%%%%%%%%%%%%%%%%%%%%%%%%%%  modified TRCA
                for sub_band=1:num_of_subbands
                    W_mTRCA=[];
                    trca_X1=zeros(d2,sig_len,length(Freq2));
                    trca_X2=zeros(d2,sig_len*num_of_trials,length(Freq2));
                    for kk=1:length(Freq2)
                        for tr=1:num_of_trials
                            X0=reshape(subband_signal(sub_band).SSVEPdata2(:,1:sig_len,idx_traindata(tr),kk),d2,sig_len);
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,length(X0));
                                X0=X0./(std(X0')'*ones(1,length(X0)));
                            end
                            trca_X1(:,:,kk)=trca_X1(:,:,kk)+X0;
                            trca_X2(:,(tr-1)*sig_len+1:tr*sig_len,kk)=X0;
                        end
                    end
                    for jj=1:length(Freq2)    
                        S1=trca_X1(:,:,jj)*trca_X1(:,:,jj)'-trca_X2(:,:,jj)*trca_X2(:,:,jj)'; 
                        Q1=trca_X2(:,:,jj)*trca_X2(:,:,jj)';    
                        
                        Q0=zeros(size(Q));
                        S0=zeros(size(S));
                        for kk=1:length(Freq2)
                            if kk==jj
                            else
                                S0=S0+trca_X1(:,:,jj)*trca_X1(:,:,kk)'+trca_X1(:,:,kk)*trca_X1(:,:,jj)';                                                    
                                Q0=Q0+trca_X2(:,:,kk)*trca_X2(:,:,kk)';
                            end
                        end
                        S=2*S1-S0/(length(Freq2)-1);
                        Q=(Q1+Q0/(length(Freq2)-1))/2;
                        
                        [eig_v1,eig_d1]=eig(Q\S);
                        [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                        eig_vec=eig_v1(:,sort_idx);
                        W_mTRCA=[W_mTRCA eig_vec(:,1)];
                    end
                    subband_signal(sub_band).Wx0_mTRCA=W_mTRCA;
                end

%%%%%%%%%%%%%%%%%%%%%%%%%%%  My_self_modified TRCA
                for sub_band=1:num_of_subbands
                    W_mTRCA=[];
                    trca_X1=zeros(d2,sig_len,length(Freq2));
                    trca_X2=zeros(d2,sig_len*(num_of_trials+Na),length(Freq2));
                    for kk=1:length(Freq2)
                        for tr=1:(num_of_trials+Na)
                            X0=reshape(subband_signal(sub_band).SSVEPdata6(:,1:sig_len,tr,kk),d2,sig_len);
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,length(X0));
                                X0=X0./(std(X0')'*ones(1,length(X0)));
                            end
                            trca_X1(:,:,kk)=trca_X1(:,:,kk)+X0;
                            trca_X2(:,(tr-1)*sig_len+1:tr*sig_len,kk)=X0;
                        end
                    end
                    for jj=1:length(Freq2)    
                        S1=trca_X1(:,:,jj)*trca_X1(:,:,jj)'-trca_X2(:,:,jj)*trca_X2(:,:,jj)'; 
                        Q1=trca_X2(:,:,jj)*trca_X2(:,:,jj)';    

                        Q0=zeros(size(Q));
                        S0=zeros(size(S));
                        for kk=1:length(Freq2)
                            if kk==jj
                            else
                                S0=S0+trca_X1(:,:,jj)*trca_X1(:,:,kk)'+trca_X1(:,:,kk)*trca_X1(:,:,jj)';                                                    
                                Q0=Q0+trca_X2(:,:,kk)*trca_X2(:,:,kk)';
                            end
                        end
                        S=2*S1-S0/(length(Freq2)-1);
                        Q=(Q1+Q0/(length(Freq2)-1))/2;

                        [eig_v1,eig_d1]=eig(Q\S);
                        [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                        eig_vec=eig_v1(:,sort_idx);
                        W_mTRCA=[W_mTRCA eig_vec(:,1)];
                    end
                    subband_signal(sub_band).Wx1_mTRCA=W_mTRCA;
                end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  TRCA-R
                for sub_band=1:num_of_subbands
                    W_TRCAR=[];
                    for jj=1:length(Freq2)  
                        trca_X=[];
                        if (TRCAwithRef==1)
                            Ref=ref_signal_nh(Freq22(jj),Fs,0,sig_len,num_of_harmonics);
                            [Q_ref1,R_ref1]=qr(Ref',0);
                            ref_matrix=Q_ref1*Q_ref1';
                        else
                            ref_matrix=eye(sig_len);
                        end

                        LL=repmat(ref_matrix,num_of_trials);
                        
                        if (num_of_trials==5)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix);
                        elseif (num_of_trials==4)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix,ref_matrix);
                        elseif (num_of_trials==3)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix);
                        elseif (num_of_trials==2)
                            LL=LL-blkdiag(ref_matrix,ref_matrix);
                        else
                        end
                        
                        for tr=1:num_of_trials
                            X0=reshape(subband_signal(sub_band).SSVEPdata2(:,1:sig_len,idx_traindata(tr),jj),d2,sig_len);
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,length(X0));
                                X0=X0./(std(X0')'*ones(1,length(X0)));
                            end
                            trca_X=[trca_X;X0'];
                        end
                        S=trca_X'*LL*trca_X;
                        Q=trca_X'*trca_X;
                        [eig_v1,eig_d1]=eig(Q\S);
                        [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                        eig_vec=eig_v1(:,sort_idx);
                        W_TRCAR=[W_TRCAR eig_vec(:,1)];
                    end
                    subband_signal(sub_band).Wx0_RTRCA=W_TRCAR;                    
                end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  My_self_TRCA-R
                for sub_band=1:num_of_subbands
                    W_TRCAR=[];
                    for jj=1:length(Freq2)  
                        trca_X=[];
                        if (TRCAwithRef==1)
                            Ref=ref_signal_nh(Freq22(jj),Fs,0,sig_len,num_of_harmonics);
                            [Q_ref1,R_ref1]=qr(Ref',0);
                            ref_matrix=Q_ref1*Q_ref1';
                        else
                            ref_matrix=eye(sig_len);
                        end
                        %
                        new_num_of_trials = (num_of_trials+Na);
                        LL=repmat(ref_matrix,new_num_of_trials);
                        if (new_num_of_trials==10)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix);
                        elseif (new_num_of_trials==9)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix);
                        elseif (new_num_of_trials==8)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix);
                        elseif (new_num_of_trials==7)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix);
                        elseif (new_num_of_trials==6)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix);
                        elseif (new_num_of_trials==5)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix);
                        elseif (new_num_of_trials==4)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix,ref_matrix);
                        elseif (new_num_of_trials==3)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix);
                        elseif (new_num_of_trials==2)
                            LL=LL-blkdiag(ref_matrix,ref_matrix);
                        else
                        end
                        
                        for tr=1:(num_of_trials+Na)
                            X0=reshape(subband_signal(sub_band).SSVEPdata6(:,1:sig_len,tr,jj),d2,sig_len);
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,length(X0));
                                X0=X0./(std(X0')'*ones(1,length(X0)));
                            end
                            trca_X=[trca_X;X0'];
                        end
                        S=trca_X'*LL*trca_X;
                        Q=trca_X'*trca_X;
                        [eig_v1,eig_d1]=eig(Q\S);
                        [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                        eig_vec=eig_v1(:,sort_idx);
                        W_TRCAR=[W_TRCAR eig_vec(:,1)];
                    end
                    subband_signal(sub_band).Wx1_RTRCA=W_TRCAR;                    
                end



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  escTRCA
                for sub_band=1:num_of_subbands
                    for jj=1:length(Freq2)  
                        % current reference
                        ref1_now=ref_signal_nh(Freq22(jj),Fs,0,sig_len,num_of_harmonics);
                        % scTRCA
                        scTRCA_X1=[];
                        scTRCA_X2=[];
                        for tr=1:num_of_trials
                            X0=reshape(subband_signal(sub_band).SSVEPdata2(:,1:sig_len,idx_traindata(tr),jj),d2,sig_len);
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,length(X0));
                                X0=X0./(std(X0')'*ones(1,length(X0)));
                            end
                            scTRCA_X1=[scTRCA_X1,X0];
                            scTRCA_X2(:,:,tr)=X0;
                        end
                        XXa{1}=scTRCA_X1;
                        XXa{2}=ref1_now;
                        XXb{1}=scTRCA_X2;
                        XXb{2}=ref1_now;
                        % wn
                        wn = scTRCA(XXa, XXb);
                        W_scTRCA0(sub_band).w1(:, jj) = wn(1:Nchannel, :);
                        W_scTRCA0(sub_band).w2(:, jj) = wn(Nchannel+1:end, :);
                    end
                end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  My_self_escTRCA
                for sub_band=1:num_of_subbands
                    for jj=1:length(Freq2)  
                        % current reference
                        ref1_now=ref_signal_nh(Freq22(jj),Fs,0,sig_len,num_of_harmonics);
                        % scTRCA
                        scTRCA_X1=[];
                        scTRCA_X2=[];
                        for tr=1:(num_of_trials+Na)
                            X0=reshape(subband_signal(sub_band).SSVEPdata6(:,1:sig_len,tr,jj),d2,sig_len);
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,length(X0));
                                X0=X0./(std(X0')'*ones(1,length(X0)));
                            end
                            scTRCA_X1=[scTRCA_X1,X0];
                            scTRCA_X2(:,:,tr)=X0;
                        end
                        XXa{1}=scTRCA_X1;
                        XXa{2}=ref1_now;
                        XXb{1}=scTRCA_X2;
                        XXb{2}=ref1_now;
                        % wn
                        wn = scTRCA(XXa, XXb);
                        W_scTRCA1(sub_band).w1(:, jj) = wn(1:Nchannel, :);
                        W_scTRCA1(sub_band).w2(:, jj) = wn(Nchannel+1:end, :);
                    end
                end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  PRCA
            % 是否选择相位对齐
                for sub_band=1:num_of_subbands
                    Wz = [];
                    subband_signal(sub_band).new_period_tempalte_0 = zeros(length(Freq2),d2,sig_len);
                    for jj = 1:length(Freq2)
                        new_period_data = [];
                        for tr = 1:num_of_trials
                            training_data = reshape(subband_signal(sub_band).SSVEPdata2(:,1:sig_len,idx_traindata(tr),jj),d2,sig_len);
                            if flag==1
                                training_data = training_data-mean(training_data,2)*ones(1,length(training_data));
                                training_data = training_data./(std(training_data')'*ones(1,length(training_data)));
                            end
                            %% 非相位对齐方法
                            Pn = floor(size(training_data,2)*Freq22(jj)/Fs);% 周期数
                            Ln = floor(Fs/(Freq22(jj)));% 每个周期的采样点数
                            % 构建三维张量
                            new_period_data_1 = zeros(size(training_data,1),Ln,Pn);
                            for pp = 1:Pn
                                new_period_data_1(:,:,pp) = training_data(:,1+(pp-1)*Ln:pp*Ln);
                            end
                            new_period_data = cat(3,new_period_data,new_period_data_1);
                        end
                        % 单周期模板平均化处理
                        new_period_template_1 = squeeze(mean(new_period_data,3));
                        l = sig_len- floor(sig_len/Ln)* Ln;
                        new_period_template_2 = new_period_template_1(:,1:l);
                        new_period_1 = [];
                        % for pp = 1:floor(size(training_data,2)/Ln)
                        for pp = 1:floor(sig_len/Ln)
                            new_period_1 = [new_period_1,new_period_template_1];
                        end
                        new_period_template = [new_period_1,new_period_template_2];
                        subband_signal(sub_band).new_period_tempalte_0(jj,:,:) = new_period_template;
                        % PRCA空间滤波器获取
                        trca_X2=[];
                        trca_X1=zeros((size(training_data,1)),Ln);
                        % 获取实际训练样本的协方差矩阵
                        for tr=1:size(new_period_data,3)
                            X0=squeeze(new_period_data(:,:,tr));
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,size(X0,2));%这里有个BUG，高频的时候，这里最长的数组维度不一定是第二个了
                                X0=X0./(std(X0')'*ones(1,size(X0,2)));
                            end
                            trca_X1=trca_X1+X0;
                            trca_X2=[trca_X2;X0'];
                        end
                        % 空间滤波器求解
                        S=trca_X1*trca_X1'- trca_X2'*trca_X2;
                        Q=trca_X2'*trca_X2;
                        [eig_v1,eig_d1]=eig(Q\S);
                        [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                        eig_vec=eig_v1(:,sort_idx);
                        Wz=[Wz eig_vec(:,1)];
                        % end  
                    end
                    subband_signal(sub_band).Wz_ePRCA0 = Wz;
                end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  My_self_PRCA
            % 是否选择相位对齐
                for sub_band=1:num_of_subbands
                    Wz = [];
                    subband_signal(sub_band).new_period_tempalte_1 = zeros(length(Freq2),d2,sig_len);
                    for jj = 1:length(Freq2)
                        new_period_data = [];
                        for tr = 1:(num_of_trials+Na)
                            training_data = reshape(subband_signal(sub_band).SSVEPdata6(:,1:sig_len,tr,jj),d2,sig_len);
                            if flag==1
                                training_data = training_data-mean(training_data,2)*ones(1,length(training_data));
                                training_data = training_data./(std(training_data')'*ones(1,length(training_data)));
                            end
                            %% 非相位对齐方法
                            Pn = floor(size(training_data,2)*Freq22(jj)/Fs);% 周期数
                            Ln = floor(Fs/(Freq22(jj)));% 每个周期的采样点数
                            % 构建三维张量
                            new_period_data_1 = zeros(size(training_data,1),Ln,Pn);
                            for pp = 1:Pn
                                new_period_data_1(:,:,pp) = training_data(:,1+(pp-1)*Ln:pp*Ln);
                            end
                            new_period_data = cat(3,new_period_data,new_period_data_1);
                        end
                        % 单周期模板平均化处理
                        new_period_template_1 = squeeze(mean(new_period_data,3));
                        l = sig_len- floor(sig_len/Ln)* Ln;
                        new_period_template_2 = new_period_template_1(:,1:l);
                        new_period_1 = [];
                        % for pp = 1:floor(size(training_data,2)/Ln)
                        for pp = 1:floor(sig_len/Ln)
                            new_period_1 = [new_period_1,new_period_template_1];
                        end
                        new_period_template = [new_period_1,new_period_template_2];
                        subband_signal(sub_band).new_period_tempalte_1(jj,:,:) = new_period_template;
                        % PRCA空间滤波器获取
                        trca_X2=[];
                        trca_X1=zeros((size(training_data,1)),Ln);
                        % 获取实际训练样本的协方差矩阵
                        for tr=1:size(new_period_data,3)
                            X0=squeeze(new_period_data(:,:,tr));
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,size(X0,2));%这里有个BUG，高频的时候，这里最长的数组维度不一定是第二个了
                                X0=X0./(std(X0')'*ones(1,size(X0,2)));
                            end
                            trca_X1=trca_X1+X0;
                            trca_X2=[trca_X2;X0'];
                        end
                        % 空间滤波器求解
                        S=trca_X1*trca_X1'- trca_X2'*trca_X2;
                        Q=trca_X2'*trca_X2;
                        [eig_v1,eig_d1]=eig(Q\S);
                        [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                        eig_vec=eig_v1(:,sort_idx);
                        Wz=[Wz eig_vec(:,1)];
                        % end  
                    end
                    subband_signal(sub_band).Wz_ePRCA1 = Wz;
                end
  

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%   TDCA
                for sub_band=1:num_of_subbands
                    for jj=1:length(Freq2)
                        Ref=ref_signal_nh(Freq22(jj),Fs,0,sig_len,num_of_harmonics);
                        [Q_ref1,R_ref1]=qr(Ref',0);
                        P=Q_ref1*Q_ref1';
                        for tr=1:num_of_trials
                            traindata_1a=[];
                            for dn=1:num_of_delay
                                traindata=reshape(subband_signal(sub_band).SSVEPdata2(:,[dn:sig_len+dn-1],idx_traindata(tr),jj),d2,sig_len);
                                traindata=traindata-mean(traindata,2)*ones(1,length(traindata));
                                traindata=traindata./(std(traindata')'*ones(1,length(traindata)));
                                traindata_1a=[traindata_1a;traindata];
                            end
                            traindata_1a_P=traindata_1a*P;
                            traindata_1a_P=traindata_1a_P-mean(traindata_1a_P,2)*ones(1,size(traindata_1a_P,2));
                            traindata_1a_P=traindata_1a_P./(std(traindata_1a_P')'*ones(1,size(traindata_1a_P,2)));
                            Xa(:,:,tr,jj)=[traindata_1a traindata_1a_P];
                        end
                        Xa_train0(:,:,jj,sub_band)=mean(Xa(:,:,:,jj),3);
                    end
    
                    Sb=zeros(num_of_delay*d2);
                    Sw=zeros(num_of_delay*d2);
                    for jj=1:length(Freq2)
                        for tr=1:num_of_trials
                            if length(idx_traindata)==1
                                X_tmp=Xa(:,:,tr,jj);
                            else
                                X_tmp=Xa(:,:,tr,jj)-mean(Xa(:,:,:,jj),3);
                            end
                            Sw=Sw+X_tmp*X_tmp'/length(idx_traindata);
                        end
                        tmp=mean(Xa(:,:,:,jj),3)-mean(mean(Xa,4),3);
                        Sb=Sb+tmp*tmp'/length(Freq2);
                    end
    
                    [eig_v1,eig_d1]=eig(Sw\Sb);
                    [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                    eig_vec=eig_v1(:,sort_idx(1:num_of_k));
                    subband_signal(sub_band).Wx0_TDCA=eig_vec;
                end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  My_self_TDCA     
                %有个问题，要不要取当前数据长度？还是等最后
                for sub_band=1:num_of_subbands 
                    Wz=[];
                    for jj=1:length(Freq2)
                        Ref=ref_signal_nh(Freq22(jj),Fs,0,sig_len,num_of_harmonics);
                        [Q_ref1,R_ref1]=qr(Ref',0);
                        P=Q_ref1*Q_ref1';
                        for tr=1:(num_of_trials+Na)
                            traindata_1a=[];
                            for dn=1:num_of_delay
                                traindata=reshape(subband_signal(sub_band).SSVEPdata6(:,[dn:sig_len+dn-1],tr,jj),d2,sig_len);
                                traindata=traindata-mean(traindata,2)*ones(1,length(traindata));
                                traindata=traindata./(std(traindata')'*ones(1,length(traindata)));
                                traindata_1a=[traindata_1a;traindata];
                            end
                            traindata_1a_P=traindata_1a*P;
                            traindata_1a_P=traindata_1a_P-mean(traindata_1a_P,2)*ones(1,size(traindata_1a_P,2));
                            traindata_1a_P=traindata_1a_P./(std(traindata_1a_P')'*ones(1,size(traindata_1a_P,2)));
                            Xa(:,:,tr,jj)=[traindata_1a traindata_1a_P];
                        end
                        Xa_train1(:,:,jj,sub_band)=mean(Xa(:,:,:,jj),3);
                    end
                    Sb=zeros(num_of_delay*d2);
                    Sw=zeros(num_of_delay*d2);
                    for jj=1:length(Freq2)
                        for tr=1:(num_of_trials+Na)
                            if length(idx_traindata)==1
                                X_tmp=Xa(:,:,tr,jj);
                            else
                                X_tmp=Xa(:,:,tr,jj)-mean(Xa(:,:,:,jj),3);
                            end
                            Sw=Sw+X_tmp*X_tmp'/(num_of_trials+Na);
                        end
                        tmp=mean(Xa(:,:,:,jj),3)-mean(mean(Xa,4),3);
                        Sb=Sb+tmp*tmp'/length(Freq2);
                    end
    
                    [eig_v1,eig_d1]=eig(Sw\Sb);
                    [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                    eig_vec=eig_v1(:,sort_idx(1:num_of_k));
                    subband_signal(sub_band).Wx1_TDCA=eig_vec;
                end



% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%   Same_TDCA_TRCA       
%                 %有个问题，要不要取当前数据长度？还是等最后
% 
%                 % 获取每个子代对应的正余弦参考模板的谐波数
%                 subband_number = zeros(num_of_subbands,length(Freq2));
%                 for k = 1:num_of_subbands
%                     Nh = 1;
%                     for tg = 1:length(Freq2)
%                         f_cut = Freq22(tg) * k;
%                         while((Freq22(tg) * Nh<f_cut))
%                             Nh = Nh + 1;
%                             % subband_number(k,tg) = Nh;
%                         end 
%                         subband_number(6-k,tg) = Nh;
%                         Nh = 1;
%                     end
%                 end
% 
%                  %% 数据增强，增强数量为4
%                  generation_number = Na;
%                  noise_intensity = 0.05;
% 
%                 for sub_band=1:num_of_subbands 
%                     n_ch=d2;
%                     Wz=[];
%                     for jj=1:length(Freq2)
%                         SSVEPdata3(:,1:1:sig_len+num_of_delay-1,:,jj)=mean(subband_signal(sub_band).SSVEPdata2(:,1:sig_len+num_of_delay-1,idx_traindata,jj),3);
%                         source_template_signal=reshape(SSVEPdata3(:,1:sig_len+num_of_delay-1,:,jj),d2,[]);
%                         % 获取源域信号中的正余弦参考模板
%                          % Nh_paremeter = subband_number(sub_band,jj);
%                          Nh_paremeter = 2;
%                          ref_target = generation_sin_cos_template(Freq22(jj),sig_len+num_of_delay-1,Fs,0,Nh_paremeter);%$
%                          mix_martic = source_template_signal * ref_target' * inv(ref_target * ref_target');
%                          % 重构SSVEP成分信号
%                          constrcut_signal = mix_martic * ref_target;
%                          % 计算重构SSVEP成分部分的均值和方差?或者原始信号的均值和方差
%                          constrcut_signal_var = var(constrcut_signal,0,2);
%                          % 生成协方差矩阵？或者换randn函数来添加高斯白噪声
%                          cover_martic = diag(constrcut_signal_var);
% 
% 
%                         Ref=ref_signal_nh(Freq22(jj),Fs,0,sig_len,num_of_harmonics);
%                         [Q_ref1,R_ref1]=qr(Ref',0);
%                         P=Q_ref1*Q_ref1';
% 
%                         for number = 1:generation_number
%                             % 产生均值为 0，方差为 cover_martic 的多元高斯白噪声
%                             mu = zeros(1,size(source_template_signal,1));
%                             Sigma = cover_martic;
%                             [px,py] = size(source_template_signal);
%                             noise = mvnrnd(mu,Sigma,py)';
%                             consruct_source_signal(:,:,number) = noise_intensity * noise + constrcut_signal;
%                             e_new=norm(source_template_signal - consruct_source_signal(:,:,number));%根据当前的W最小二乘的差
%                         end
%                         SSVEPdata5(:,1:sig_len+num_of_delay-1,:,jj) = consruct_source_signal;
%                         %这里已经生成了对齐后的4个新数据了，下一步就是利用新数据去训练W空间滤波器
%                         subband_signal(sub_band).SSVEPdata7(:,1:sig_len+num_of_delay-1,:,jj) = cat(3, subband_signal(sub_band).SSVEPdata2(:,1:sig_len+num_of_delay-1,idx_traindata,jj), SSVEPdata5(:,1:sig_len+num_of_delay-1,:,jj));
%                         trca_X2=[];
%                         trca_X1=zeros(d2,sig_len);%通道数*数据长度
% 
%                         for tr=1:(num_of_trials+Na)
%                             X0=reshape(subband_signal(sub_band).SSVEPdata7(:,1:sig_len,tr,jj),d2,sig_len);
%                             X0=X0-mean(X0,2)*ones(1,length(X0));
%                             X0=X0./(std(X0')'*ones(1,length(X0)));
%                             trca_X1=trca_X1+X0;
%                             trca_X2=[trca_X2;X0'];
% 
%                             traindata_1a=[];
%                             for dn=1:num_of_delay
%                                 traindata=reshape(subband_signal(sub_band).SSVEPdata7(:,[dn:sig_len+dn-1],tr,jj),d2,sig_len);
%                                 traindata=traindata-mean(traindata,2)*ones(1,length(traindata));
%                                 traindata=traindata./(std(traindata')'*ones(1,length(traindata)));
%                                 traindata_1a=[traindata_1a;traindata];
%                             end
%                             traindata_1a_P=traindata_1a*P;
%                             traindata_1a_P=traindata_1a_P-mean(traindata_1a_P,2)*ones(1,size(traindata_1a_P,2));
%                             traindata_1a_P=traindata_1a_P./(std(traindata_1a_P')'*ones(1,size(traindata_1a_P,2)));
%                             Xa(:,:,tr,jj)=[traindata_1a traindata_1a_P];
%                         end
%                         S=trca_X1*trca_X1'-trca_X2'*trca_X2;
%                         Q=trca_X2'*trca_X2;
%                         [eig_v1,eig_d1]=eig(Q\S);
%                         [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
%                         eig_vec=eig_v1(:,sort_idx);
%                         Wz=[Wz eig_vec(:,1)];
% 
%                         Xa_train2(:,:,jj,sub_band)=mean(Xa(:,:,:,jj),3);
%                     end
%                     subband_signal(sub_band).Wx2_eTRCA=Wz;%增加基频信号后的TRCA空间滤波器
% 
%                     Sb=zeros(num_of_delay*d2);
%                     Sw=zeros(num_of_delay*d2);
%                     for jj=1:length(Freq2)
%                         for tr=1:(num_of_trials+Na)
%                             if length(idx_traindata)==1
%                                 X_tmp=Xa(:,:,tr,jj);
%                             else
%                                 X_tmp=Xa(:,:,tr,jj)-mean(Xa(:,:,:,jj),3);
%                             end
%                             Sw=Sw+X_tmp*X_tmp'/(num_of_trials+Na);
%                         end
%                         tmp=mean(Xa(:,:,:,jj),3)-mean(mean(Xa,4),3);
%                         Sb=Sb+tmp*tmp'/length(Freq2);
%                     end
% 
%                     [eig_v1,eig_d1]=eig(Sw\Sb);
%                     [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
%                     eig_vec=eig_v1(:,sort_idx(1:num_of_k));
%                     subband_signal(sub_band).Wx2_TDCA=eig_vec;
%                 end


                for i=1:length(Freq2)%生成模版信号
                    for sub_band=1:num_of_subbands
                        subband_signal(sub_band).templates_target1(i,:,1:sig_len)=mean(subband_signal(sub_band).SSVEPdata6(:,1:sig_len,:,i),3); %添加基频信息模版
                        subband_signal(sub_band).templates_target0(i,:,1:sig_len)=mean(subband_signal(sub_band).SSVEPdata2(:,1:sig_len,idx_traindata(1:num_of_trials),i),3);  %原始信号模版
                        % subband_signal(sub_band).templates_target3(i,:,1:sig_len)=mean(subband_signal(sub_band).SSVEPdata7(:,1:sig_len,:,i),3); %添加SAME信息模版
                    end
                end
                
                %%%%%%%%%%%开始测试
                 for i=1:1:d4           %刺激
                     for sub_band=1:num_of_subbands
                        %% 切比雪夫滤波器参数
                        % Chebyshev Type I filter design（8-90HZ带通滤波）
                        % Wp1 = [(sub_band*Freq22(i))/(Fs/2) 90/(Fs/2)];  %指定了带通滤波器的通带边界频率范围，单位为 Hz。Fs/2 表示 Nyquist 频率，即采样频率的一半。
                        % Ws1 = [(sub_band*Freq22(i)-2)/(Fs/2) 100/(Fs/2)];   %指定了带通滤波器的阻带边界频率范围，单位为 Hz。这里的 (8*k-2) 和 100 是经验性的选择，可以根据具体需求进行调整。
                        Wp1 = [(sub_band*20)/(Fs/2) 90/(Fs/2)];  %指定了带通滤波器的通带边界频率范围，单位为 Hz。Fs/2 表示 Nyquist 频率，即采样频率的一半。
                        Ws1 = [(sub_band*20-2)/(Fs/2) 100/(Fs/2)];   %指定了带通滤波器的阻带边界频率范围，单位为 Hz。这里的 (8*k-2) 和 100 是经验性的选择，可以根据具体需求进行调整。
                        % 
            
                        [N,Wn] = cheb1ord(Wp1,Ws1,3,40);  %使用切比雪夫 Type I 方法设计滤波器的阶数 N 和归一化截止频率 Wn。参数 3 表示滤波器的通带波纹为 3 dB，参数 40 表示阻带衰减为 40 dB。
                        [bpB1,bpA1] = cheby1(N,0.5,Wn);
                
                        for j=1:1:d5        %trials 
                            y1=reshape(eeg1(:,:,i,j),d2,d3);
                            y1 = filtfilt(notchB, notchA, y1.'); %notch
                            y1 = y1.';
                            y2=reshape(eeg2(:,:,i,j),d2,d3);     
                            y2 = filtfilt(notchB, notchA, y2.'); %notch
                            y2 = y2.';
                            for ch_no=1:d2  %通道
                                tmp1=filtfilt(bpB1,bpA1,y1(ch_no,:));
                                tmp2=filtfilt(bpB1,bpA1,y2(ch_no,:));
                                % y_sb_1 = resample(tmp1,1000,Fs);
                                % y_sb_2 = resample(tmp2,1000,Fs);
                                % y_sb1(ch_no,:) = y_sb_1;
                                % y_sb2(ch_no,:) = y_sb_2;
            
                                y_sb1(ch_no,:) = tmp1;
                                y_sb2(ch_no,:) = tmp2;
                                %原来eeg留下了535个采样点，每个子带都把第一个0.14秒数据剔除掉，因此保留了1250点
                            end
                            subband_signal(sub_band).TESTdata1(:,:,j,i)=reshape(y_sb1,d2,length(y_sb1),1,1);
                            subband_signal(sub_band).TESTdata2(:,:,j,i)=reshape(y_sb2,d2,length(y_sb2),1,1);
            
                        end
                     end
                 end
               
                seq=randperm(seed,length(Freq2));%生成一个测试刺激信号数量的随机数，随机测试。
                test_signal=zeros(d2,sig_len);
                % subband_signal = PRCA_training(num_of_subbands,length(Freq2),subband_signal,idx_traindata,sig_len,Freq2,Fs,1,9);
                for run_trials = 1:d5-num_of_trials   
                    for test_fri=1:length(seq)
                        for sub_band=1:num_of_subbands
                            test_signal=subband_signal(sub_band).TESTdata2(:,1:sig_len,idx_testdata(run_trials),seq(test_fri));
                            if flag==1
                                test_signal=test_signal-mean(test_signal,2)*ones(1,length(test_signal));
                                test_signal=test_signal./(std(test_signal')'*ones(1,length(test_signal))); 
                            end
                            for jia = 1:length(Freq1)%对所有刺激进行遍历
                                template0=reshape(subband_signal(sub_band).templates_target0(jia,:,1:sig_len),d2,sig_len);
                                if flag==1
                                    template0=template0-mean(template0,2)*ones(1,length(template0));
                                    template0=template0./(std(template0')'*ones(1,length(template0)));
                                end
                                cr1=corrcoef(subband_signal(sub_band).Wx0_eTRCA'*test_signal,subband_signal(sub_band).Wx0_eTRCA'*template0);
                                TRCAR0(sub_band,jia)=cr1(1,2);
                                %===============%TRCA

                                template1=reshape(subband_signal(sub_band).templates_target1(jia,:,1:sig_len),d2,sig_len);
                                if flag==1
                                    template1=template1-mean(template1,2)*ones(1,length(template1));
                                    template1=template1./(std(template1')'*ones(1,length(template1)));
                                end
                                cr2=corrcoef(subband_signal(sub_band).Wx1_eTRCA'*test_signal,subband_signal(sub_band).Wx1_eTRCA'*template1);
                                TRCAR1(sub_band,jia)=cr2(1,2);
                                %===============%My_self_TRCA

                                cr3=corrcoef(subband_signal(sub_band).Wx0_mTRCA'*test_signal,subband_signal(sub_band).Wx0_mTRCA'*template0);
                                MTRCAR0(sub_band,jia)=cr3(1,2);
                                %===============%MTRCA

                                cr4=corrcoef(subband_signal(sub_band).Wx1_mTRCA'*test_signal,subband_signal(sub_band).Wx1_mTRCA'*template1);
                                MTRCAR1(sub_band,jia)=cr4(1,2);
                                %===============%My_self_MTRCA

                                cr5=corrcoef(subband_signal(sub_band).Wx0_RTRCA'*test_signal,subband_signal(sub_band).Wx0_RTRCA'*template0);
                                RTRCAR0(sub_band,jia)=cr5(1,2);
                                %===============%TRCA-R

                                cr6=corrcoef(subband_signal(sub_band).Wx1_RTRCA'*test_signal,subband_signal(sub_band).Wx1_RTRCA'*template1);
                                RTRCAR1(sub_band,jia)=cr6(1,2);
                                %===============%My_self_TRCA-R

                                ref1=ref_signal_nh(Freq22(jia),Fs,0,sig_len,num_of_harmonics);
                                dr1=corrcoef((W_scTRCA0(sub_band).w1' * test_signal),(W_scTRCA0(sub_band).w2' * ref1));
                                dr2=corrcoef((W_scTRCA0(sub_band).w1' * test_signal),(W_scTRCA0(sub_band).w1' * template0));
                                scTRCAR0(sub_band,jia)=sign(dr1(1,2))*dr1(1,2)^2+sign(dr2(1,2))*dr2(1,2)^2;
                                %===============%SCTRCA

                                dr1=corrcoef((W_scTRCA1(sub_band).w1' * test_signal),(W_scTRCA1(sub_band).w2' * ref1));
                                dr2=corrcoef((W_scTRCA1(sub_band).w1' * test_signal),(W_scTRCA1(sub_band).w1' * template1));
                                scTRCAR1(sub_band,jia)=sign(dr1(1,2))*dr1(1,2)^2+sign(dr2(1,2))*dr2(1,2)^2;
                                %===============%My_self_SCTRCA

                                template2=reshape(subband_signal(sub_band).new_period_tempalte_0(jia,:,1:sig_len),d2,sig_len);
                                if flag==1
                                    template2=template2-mean(template2,2)*ones(1,length(template2));
                                    template2=template2./(std(template2')'*ones(1,length(template2)));
                                end
                                cr4=corrcoef(subband_signal(sub_band).Wz_ePRCA0'*test_signal,subband_signal(sub_band).Wz_ePRCA0'*template2);
                                EPRCA0(sub_band,jia)=cr4(1,2);
                                %===============%EPRCA的信号

                                template3=reshape(subband_signal(sub_band).new_period_tempalte_1(jia,:,[1:sig_len]),d2,sig_len);
                                if flag==1
                                    template3=template3-mean(template3,2)*ones(1,length(template3));
                                    template3=template3./(std(template3')'*ones(1,length(template3)));
                                end
                                cr2=corrcoef(subband_signal(sub_band).Wz_ePRCA1'*test_signal,subband_signal(sub_band).Wz_ePRCA1'*template3);
                                EPRCA1(sub_band,jia)=cr2(1,2);
                                %===============%My_self_EPRCA的信号

                                % template3=reshape(subband_signal(sub_band).templates_target3(jia,:,1:sig_len),d2,sig_len);
                                % if flag==1
                                %     template3=template3-mean(template3,2)*ones(1,length(template3));
                                %     template3=template3./(std(template3')'*ones(1,length(template3)));
                                % end
                                % cr5=corrcoef(subband_signal(sub_band).Wx2_eTRCA'*test_signal,subband_signal(sub_band).Wx2_eTRCA'*template3);
                                % TRCAR2(sub_band,jia)=cr5(1,2);
                                % %TRCA-SAME

                                
                                %===============TDCA==================
                                if (num_of_trials==1)
                                    % num_of_trials cannot be less than 2
                                    TDCAR0(sub_band,jia)=0;
                                else
                                    test_signal_1a=[];
                                    for dn=1:num_of_delay
                                        z=[test_signal(:,dn:end) zeros(length(ch_used),dn-1)];
                                        test_signal_1a=[test_signal_1a;z];
                                    end
    
                                    Ref=ref_signal_nh(Freq22(jia),Fs,0,sig_len,num_of_harmonics);
                                    [Q_ref1,R_ref1]=qr(Ref',0);
                                    P=Q_ref1*Q_ref1';
                                    test_signal_1a_P=test_signal_1a*P;
                                    Xb=[test_signal_1a test_signal_1a_P];
                                    W=subband_signal(sub_band).Wx0_TDCA;
                                    TDCAR0(sub_band,jia)=corr2(W'*Xb,W'*Xa_train0(:,:,jia,sub_band));
                                end
    
                                 %===============TDCA+My-self==================
                                if (num_of_trials==1)
                                    % num_of_trials cannot be less than 2
                                    TDCAR1(sub_band,jia)=0;
                                else
                                    test_signal_1a=[];
                                    for dn=1:num_of_delay
                                        z=[test_signal(:,dn:end) zeros(length(ch_used),dn-1)];
                                        test_signal_1a=[test_signal_1a;z];
                                    end
    
                                    Ref=ref_signal_nh(Freq22(jia),Fs,0,sig_len,num_of_harmonics);
                                    [Q_ref1,R_ref1]=qr(Ref',0);
                                    P=Q_ref1*Q_ref1';
                                    test_signal_1a_P=test_signal_1a*P;
                                    Xb=[test_signal_1a test_signal_1a_P];
                                    W=subband_signal(sub_band).Wx1_TDCA;
                                    TDCAR1(sub_band,jia)=corr2(W'*Xb,W'*Xa_train1(:,:,jia,sub_band));
                                end

                                % %===============TDCA+SAME==================
                                % if (num_of_trials==1)
                                %     % num_of_trials cannot be less than 2
                                %     TDCAR2(sub_band,jia)=0;
                                % else
                                %     test_signal_1a=[];
                                %     for dn=1:num_of_delay
                                %         z=[test_signal(:,dn:end) zeros(length(ch_used),dn-1)];
                                %         test_signal_1a=[test_signal_1a;z];
                                %     end
                                % 
                                %     Ref=ref_signal_nh(Freq22(jia),Fs,0,sig_len,num_of_harmonics);
                                %     [Q_ref1,R_ref1]=qr(Ref',0);
                                %     P=Q_ref1*Q_ref1';
                                %     test_signal_1a_P=test_signal_1a*P;
                                %     Xb=[test_signal_1a test_signal_1a_P];
                                %     W=subband_signal(sub_band).Wx2_TDCA;
                                %     TDCAR2(sub_band,jia)=corr2(W'*Xb,W'*Xa_train2(:,:,jia,sub_band));
                                % end
    
                               
                            end
                        end
                        TRCAR00=sum((TRCAR0).*FB_coef,1);
                        [~,idx0]=max(TRCAR00);
                        if idx0==seq(test_fri)
                            n_correct(tw_length,1)=n_correct(tw_length,1)+1;
                        end
    
                        TRCAR11=sum((TRCAR1).*FB_coef,1);
                        [~,idx1]=max(TRCAR11);
                        if idx1==seq(test_fri)
                            n_correct(tw_length,2)=n_correct(tw_length,2)+1;
                        end

                        MTRCAR00=sum((MTRCAR0).*FB_coef,1);
                        [~,idx2]=max(MTRCAR00);
                        if idx2==seq(test_fri)
                            n_correct(tw_length,3)=n_correct(tw_length,3)+1;
                        end

                        MTRCAR11=sum((MTRCAR1).*FB_coef,1);
                        [~,idx3]=max(MTRCAR11);
                        if idx3==seq(test_fri)
                            n_correct(tw_length,4)=n_correct(tw_length,4)+1;
                        end

                        RTRCAR00=sum((RTRCAR0).*FB_coef,1);
                        [~,idx4]=max(RTRCAR00);
                        if idx4==seq(test_fri)
                            n_correct(tw_length,5)=n_correct(tw_length,5)+1;
                        end

                        RTRCAR11=sum((RTRCAR1).*FB_coef,1);
                        [~,idx5]=max(RTRCAR11);
                        if idx5==seq(test_fri)
                            n_correct(tw_length,6)=n_correct(tw_length,6)+1;
                        end

                        scTRCAR00=sum((scTRCAR0).*FB_coef,1);
                        [~,idx6]=max(scTRCAR00);
                        if idx6==seq(test_fri)
                            n_correct(tw_length,7)=n_correct(tw_length,7)+1;
                        end

                        scTRCAR11=sum((scTRCAR1).*FB_coef,1);
                        [~,idx7]=max(scTRCAR11);
                        if idx7==seq(test_fri)
                            n_correct(tw_length,8)=n_correct(tw_length,8)+1;
                        end

                        EPRCAR00=sum((EPRCA0).*FB_coef,1);
                        [~,idx2]=max(EPRCAR00);
                        if idx2==seq(test_fri)
                            n_correct(tw_length,9)=n_correct(tw_length,9)+1;
                        end

                        EPRCAR11=sum((EPRCA1).*FB_coef,1);
                        [~,idx2]=max(EPRCAR11);
                        if idx2==seq(test_fri)
                            n_correct(tw_length,10)=n_correct(tw_length,10)+1;
                        end

                        TDCAR00=sum((TDCAR0).*FB_coef,1);
                        [~,idx3]=max(TDCAR00);
                        if idx3==seq(test_fri)
                            n_correct(tw_length,11)=n_correct(tw_length,11)+1;
                        end

                        TDCAR11=sum((TDCAR1).*FB_coef,1);
                        [~,idx4]=max(TDCAR11);
                        if idx4==seq(test_fri)
                            n_correct(tw_length,12)=n_correct(tw_length,12)+1;
                        end



                        % RTRCAR00=sum((RTRCAR0).*FB_coef,1);
                        % [~,idx6]=max(RTRCAR00);
                        % if idx6==seq(test_fri)
                        %     n_correct(tw_length,7)=n_correct(tw_length,7)+1;
                        % end
                        % 
                        % TRCAR22=sum((TRCAR2).*FB_coef,1);
                        % [~,idx7]=max(TRCAR22);
                        % if idx7==seq(test_fri)
                        %     n_correct(tw_length,8)=n_correct(tw_length,8)+1;
                        % end
                        % 
                        % TDCAR22=sum((TDCAR2).*FB_coef,1);
                        % [~,idx8]=max(TDCAR22);
                        % if idx8==seq(test_fri)
                        %     n_correct(tw_length,9)=n_correct(tw_length,9)+1;
                        % end
                        % 


    
                    end
                end
             end
         end
    
        for i=1:length(TW)
            for j=1:20
                subj(sn).accuracy(i,j)=100*n_correct(i,j)/(d5-num_of_trials)/length(seq)/d5;
                subj(sn).ITR(i,j)=ITR(category,(subj(sn).accuracy(i,j)/100),60/(TW(i)+0.14));%清华数据集是1s的注释转移时间，欧洲数据集是0.5s注释转移时间
            end
        end
    end
    
for i=1:length(TW)
            aa=0;aaa=0;
            bb=0;bbb=0;
            cc=0;ccc=0;
            dd=0;ddd=0;
            ee=0;eee=0;
            ff=0;fff=0;
            gg=0;ggg=0;
            hh=0;hhh=0;
            ii=0;iii=0;
            jj=0;jjj=0;
            kk=0;kkk=0;
            ll=0;lll=0;

            for sn=1:num_of_subj
                aa=subj(sn).accuracy(i,1)+aa;aaa=subj(sn).ITR(i,1)+aaa;
                bb=subj(sn).accuracy(i,2)+bb;bbb=subj(sn).ITR(i,2)+bbb;
                cc=subj(sn).accuracy(i,3)+cc;ccc=subj(sn).ITR(i,3)+ccc;
                dd=subj(sn).accuracy(i,4)+dd;ddd=subj(sn).ITR(i,4)+ddd;
                ee=subj(sn).accuracy(i,5)+ee;eee=subj(sn).ITR(i,5)+eee;
                ff=subj(sn).accuracy(i,6)+ff;fff=subj(sn).ITR(i,6)+fff;
                gg=subj(sn).accuracy(i,7)+gg;ggg=subj(sn).ITR(i,7)+ggg;
                hh=subj(sn).accuracy(i,8)+hh;hhh=subj(sn).ITR(i,8)+hhh;
                ii=subj(sn).accuracy(i,9)+ii;iii=subj(sn).ITR(i,9)+iii;
                jj=subj(sn).accuracy(i,10)+jj;jjj=subj(sn).ITR(i,10)+jjj;
                kk=subj(sn).accuracy(i,11)+kk;kkk=subj(sn).ITR(i,11)+kkk;
                ll=subj(sn).accuracy(i,12)+ll;lll=subj(sn).ITR(i,12)+lll;


                algorithm(1).ACC_end(sn,i)=subj(sn).accuracy(i,1);%trca
                algorithm(2).ACC_end(sn,i)=subj(sn).accuracy(i,2);%trca-lst
                algorithm(3).ACC_end(sn,i)=subj(sn).accuracy(i,3);%mtrca
                algorithm(4).ACC_end(sn,i)=subj(sn).accuracy(i,4);%mtrca-lst
                algorithm(5).ACC_end(sn,i)=subj(sn).accuracy(i,5);%rtrca
                algorithm(6).ACC_end(sn,i)=subj(sn).accuracy(i,6);%rtrca-lst
                algorithm(7).ACC_end(sn,i)=subj(sn).accuracy(i,7);%sc-trca
                algorithm(8).ACC_end(sn,i)=subj(sn).accuracy(i,8);%sc-trca-lst
                algorithm(9).ACC_end(sn,i)=subj(sn).accuracy(i,9);%prca
                algorithm(10).ACC_end(sn,i)=subj(sn).accuracy(i,10);%prca-lst
                algorithm(11).ACC_end(sn,i)=subj(sn).accuracy(i,11);%tdca
                algorithm(12).ACC_end(sn,i)=subj(sn).accuracy(i,12);%tdca-lst

                algorithm(1).ITR_end(sn,i)=subj(sn).ITR(i,1);%trca
                algorithm(2).ITR_end(sn,i)=subj(sn).ITR(i,2);%trca-lst
                algorithm(3).ITR_end(sn,i)=subj(sn).ITR(i,3);%mtrca
                algorithm(4).ITR_end(sn,i)=subj(sn).ITR(i,4);%mtrca-lst
                algorithm(5).ITR_end(sn,i)=subj(sn).ITR(i,5);%rtrca
                algorithm(6).ITR_end(sn,i)=subj(sn).ITR(i,6);%rtrca-lst
                algorithm(7).ITR_end(sn,i)=subj(sn).ITR(i,7);%sc-trca
                algorithm(8).ITR_end(sn,i)=subj(sn).ITR(i,8);%sc-trca-lst
                algorithm(9).ITR_end(sn,i)=subj(sn).ITR(i,9);%prca
                algorithm(10).ITR_end(sn,i)=subj(sn).ITR(i,10);%prca-lst
                algorithm(11).ITR_end(sn,i)=subj(sn).ITR(i,11);%tdca
                algorithm(12).ITR_end(sn,i)=subj(sn).ITR(i,12);%tdca-lst

            end

            average_subject_accuracy(i,1)=aa/num_of_subj;average_subject_ITR(i,1)=aaa/num_of_subj;
            average_subject_accuracy(i,2)=bb/num_of_subj;average_subject_ITR(i,2)=bbb/num_of_subj;
            average_subject_accuracy(i,3)=cc/num_of_subj;average_subject_ITR(i,3)=ccc/num_of_subj;
            average_subject_accuracy(i,4)=dd/num_of_subj;average_subject_ITR(i,4)=ddd/num_of_subj;
            average_subject_accuracy(i,5)=ee/num_of_subj;average_subject_ITR(i,5)=eee/num_of_subj;
            average_subject_accuracy(i,6)=ff/num_of_subj;average_subject_ITR(i,6)=fff/num_of_subj;
            average_subject_accuracy(i,7)=gg/num_of_subj;average_subject_ITR(i,7)=ggg/num_of_subj;
            average_subject_accuracy(i,8)=hh/num_of_subj;average_subject_ITR(i,8)=hhh/num_of_subj;
            average_subject_accuracy(i,9)=ii/num_of_subj;average_subject_ITR(i,9)=iii/num_of_subj;
            average_subject_accuracy(i,10)=jj/num_of_subj;average_subject_ITR(i,10)=jjj/num_of_subj;
            average_subject_accuracy(i,11)=kk/num_of_subj;average_subject_ITR(i,11)=kkk/num_of_subj;
            average_subject_accuracy(i,12)=ll/num_of_subj;average_subject_ITR(i,12)=lll/num_of_subj;

            sn1=[1:num_of_subj];
            data1=algorithm(1).ACC_end(sn1,i)';STD = std(data1);std_accuracy(i,1) = STD / sqrt(length(data1));
            data2=algorithm(2).ACC_end(sn1,i)';STD = std(data2);std_accuracy(i,2) = STD / sqrt(length(data2));
            data3=algorithm(3).ACC_end(sn1,i)';STD = std(data3);std_accuracy(i,3) = STD / sqrt(length(data3));
            data4=algorithm(4).ACC_end(sn1,i)';STD = std(data4);std_accuracy(i,4) = STD / sqrt(length(data4));
            data5=algorithm(5).ACC_end(sn1,i)';STD = std(data5);std_accuracy(i,5) = STD / sqrt(length(data5));
            data6=algorithm(6).ACC_end(sn1,i)';STD = std(data6);std_accuracy(i,6) = STD / sqrt(length(data6));
            data7=algorithm(7).ACC_end(sn1,i)';STD = std(data7);std_accuracy(i,7) = STD / sqrt(length(data7));
            data8=algorithm(8).ACC_end(sn1,i)';STD = std(data8);std_accuracy(i,8) = STD / sqrt(length(data8));
            data9=algorithm(9).ACC_end(sn1,i)';STD = std(data9);std_accuracy(i,9) = STD / sqrt(length(data9));
            data10=algorithm(10).ACC_end(sn1,i)';STD = std(data10);std_accuracy(i,10) = STD / sqrt(length(data10));
            data11=algorithm(11).ACC_end(sn1,i)';STD = std(data11);std_accuracy(i,11) = STD / sqrt(length(data11));
            data12=algorithm(12).ACC_end(sn1,i)';STD = std(data12);std_accuracy(i,12) = STD / sqrt(length(data12));


            data1=algorithm(1).ITR_end(sn1,i)';STD = std(data1);std_ITR(i,1) = STD / sqrt(length(data1));
            data2=algorithm(2).ITR_end(sn1,i)';STD = std(data2);std_ITR(i,2) = STD / sqrt(length(data2));
            data3=algorithm(3).ITR_end(sn1,i)';STD = std(data3);std_ITR(i,3) = STD / sqrt(length(data3));
            data4=algorithm(4).ITR_end(sn1,i)';STD = std(data4);std_ITR(i,4) = STD / sqrt(length(data4));
            data5=algorithm(5).ITR_end(sn1,i)';STD = std(data5);std_ITR(i,5) = STD / sqrt(length(data5));
            data6=algorithm(6).ITR_end(sn1,i)';STD = std(data6);std_ITR(i,6) = STD / sqrt(length(data6));
            data7=algorithm(7).ITR_end(sn1,i)';STD = std(data7);std_ITR(i,7) = STD / sqrt(length(data7));
            data8=algorithm(8).ITR_end(sn1,i)';STD = std(data8);std_ITR(i,8) = STD / sqrt(length(data8));
            data9=algorithm(9).ITR_end(sn1,i)';STD = std(data9);std_ITR(i,9) = STD / sqrt(length(data9));
            data10=algorithm(10).ITR_end(sn1,i)';STD = std(data10);std_ITR(i,10) = STD / sqrt(length(data10));
            data11=algorithm(11).ITR_end(sn1,i)';STD = std(data11);std_ITR(i,11) = STD / sqrt(length(data11));
            data12=algorithm(12).ITR_end(sn1,i)';STD = std(data12);std_ITR(i,12) = STD / sqrt(length(data12));

end


elseif dataset==2
    num_of_subj = 30;%被试个数
    % % %%%%%%%%%%%%%
    % % 初始化函数这里是因为原始数据是1000HZ，这里用来将所有的信号进行
    % %下采样预处理致250HZ，并将脑电数据读入，其中读入程序在Downsampling文件中，
    % %只运行一次，然后就文件保存在临时数据里面通过地址读取处理后的数据。一次之后就注销了，减少运行时间。
    % for sn=1:num_of_subj   %被试遍历
    %     %% 获取第sn个被试的数据并且同时将他降采样到250HZ
    %     [data]=Initialization(sn);
    %     eeg=data(:,:,:,:,:);
    % end
    Depth = 1; %1 == Low_depth; 2 == High_depth
    Fs = 250;  %这里的采样率是下采样之后的250HZ
    latencyDelay = 0.14*Fs;
    num_of_trials=2; 
    Na=4;                               %随机取的低频信号的个数
    Nb=8;
    num_of_harmonics=2;                 % for all cca-based methods，应该是谐波数量
    num_of_subbands= 2;                  % for all cca-based methods，应该是子带数量
    flag=0; 

    num_of_wn=4;                        % for TDCA
    num_of_k=9;                         % for TDCA 子空间个数
    num_of_delay=10;                     % for TDCA
    TRCAwithRef=1;                      % For TRCA-R (1: with Ref., 0: without Ref.)
    
    min_length=1.0;
    delta_t=0.1;
    max_length=1.5;                     % [min_length:delta_t:max_length]
    TW=min_length:delta_t:max_length; %划分短时间窗口长度：1s--5s
    average_subject_accuracy = zeros(length(TW),20);
    average_subject_ITR = zeros(length(TW),20);

    %%%%%%%%%%%%%%%% time-window length (min_length:delta_t:max_length)
    % Freq1 = [15 16 17 18 19 20 21 22 23 24 26 27 28 29];%中低频
    % Freq2 = [30 32 34 36 38 40 42 44 46 48 52 54 56 58];%高频
    
    % Freq1 = [15 16 17 18 19 20 ];%中低频
    % Freq2 = [30 32 34 36 38 40  ];%高频
    
    Freq1 = [  11 12 13 14 15 16 17 18 19 20   ];%中低频
    Freq2 = [  22 24 26 28 30 32 34 36 38 40   ];%高频
    
    
    % Freq1 = [21 22 23 24 26 27 28 29];%中低频
    % Freq2 = [42 44 46 48 52 54 56 58];%高频
    frequency=[Freq1;Freq2];
    category=length(Freq2);%ITR分类数量
    ch_used=[48 54 55 56 57 58 61 62 63]; % POZ通道为56index
    Nchannel=length(ch_used);
    %%%%%%%%%
    %思路如下：首先在训练阶段，得到低频子频信号，然后在线实验中针对得到的高频信号，
    % 分别加入训练的基频信号，将其中相关性最高的定义为与倍频相关的信号作为识别
    
    seed = RandStream('mt19937ar','Seed','shuffle');
    fb_coefs = [1:num_of_subbands].^(-1.25)+0.25;
    FB_coef=fb_coefs'*ones(1,length(Freq2));
    
    for sn=1:num_of_subj   %被试遍历
        fprintf('SN= %f \n',sn);
        Fs=250;
        %% 获取第sn个被试处理好的数据,从处理好储存的位置中直接提取
        str =  'E:\Article_Reproduction\SSVEP\myself_transfer\data\2024_Tsinghua_SSVEP_1_60HZ_database\temporary data\Downsdata\';
        str = strcat(str,'Downsdata_9_',num2str(sn),'.mat\');
        subject_data = load(str);
        data = subject_data.Downsdata;
        eeg1=data(1,:,latencyDelay+1:floor(latencyDelay)+5*Fs,frequency(1,:),:);%取低频数据
        eeg2=data(1,:,latencyDelay+1:floor(latencyDelay)+5*Fs,frequency(2,:),:);%取高频数据
        [d1,d2,d3,d4,d5]=size(eeg2);%d1深度，d2通道数，d3采样点，d4频率数，d5,trials数  
    
         for i=1:1:d4           %刺激
             for sub_band=1:num_of_subbands
                %% 切比雪夫滤波器参数
                % Chebyshev Type I filter design（8-90HZ带通滤波）
                Wp1 = [(sub_band*Freq2(i))/(Fs/2) 90/(Fs/2)];  %指定了带通滤波器的通带边界频率范围，单位为 Hz。Fs/2 表示 Nyquist 频率，即采样频率的一半。
                Ws1 = [(sub_band*Freq2(i)-2)/(Fs/2) 100/(Fs/2)];   %指定了带通滤波器的阻带边界频率范围，单位为 Hz。这里的 (8*k-2) 和 100 是经验性的选择，可以根据具体需求进行调整。
                % Wp1 = [(sub_band*30)/(Fs/2) 90/(Fs/2)];  %指定了带通滤波器的通带边界频率范围，单位为 Hz。Fs/2 表示 Nyquist 频率，即采样频率的一半。
                % Ws1 = [(sub_band*30-2)/(Fs/2) 100/(Fs/2)];   %指定了带通滤波器的阻带边界频率范围，单位为 Hz。这里的 (8*k-2) 和 100 是经验性的选择，可以根据具体需求进行调整。
                % 这里测试了用陈老师的FB设计方法不如直接用倍频设计
    
                [N,Wn] = cheb1ord(Wp1,Ws1,3,40);  %使用切比雪夫 Type I 方法设计滤波器的阶数 N 和归一化截止频率 Wn。参数 3 表示滤波器的通带波纹为 3 dB，参数 40 表示阻带衰减为 40 dB。
                [bpB1,bpA1] = cheby1(N,0.5,Wn);
        
                for j=1:1:d5        %trials
                    y1=reshape(eeg1(:,:,:,i,j),d2,d3);
                    y2=reshape(eeg2(:,:,:,i,j),d2,d3);           
                    for ch_no=1:d2  %通道
                        tmp1=filtfilt(bpB1,bpA1,y1(ch_no,:));
                        tmp2=filtfilt(bpB1,bpA1,y2(ch_no,:));
                        % y_sb_1 = resample(tmp1,1000,Fs);
                        % y_sb_2 = resample(tmp2,1000,Fs);
                        % y_sb1(ch_no,:) = y_sb_1;
                        % y_sb2(ch_no,:) = y_sb_2;
    
                        y_sb1(ch_no,:) = tmp1;
                        y_sb2(ch_no,:) = tmp2;
                        %原来eeg留下了535个采样点，每个子带都把第一个0.14秒数据剔除掉，因此保留了1250点
                    end
                    subband_signal(sub_band).SSVEPdata1(:,:,j,i)=reshape(y_sb1,d2,length(y_sb1),1,1);
                    subband_signal(sub_band).SSVEPdata2(:,:,j,i)=reshape(y_sb2,d2,length(y_sb2),1,1);
    
                end
             end
         end
         % Fs=1000;
         n_correct=zeros(length(TW),20); % Count how many correct detection 9代表9种方法，但是这里我们只用了CCA所以是为了储存其他方法
         TW=min_length:delta_t:max_length; %划分短时间窗口长度：0.2s-2s
         TW_p=round(TW*Fs);% 转化为样本点数
         
         for tw_length=1:length(TW)
             clear Xa Xa_train0 Xa_train1 Xa_train2 consruct_source_signal noise
             fprintf('Testing TW %fs \n',TW(tw_length));
             sig_len=TW_p(tw_length);% 时间窗的长度就是当前数据的长度
             
             seq_0=zeros(d5,num_of_trials);
             for run=1:d5 %这里要好好理解，这里是要将所有情况都考虑到，所以称为轮数。
                %这里去考虑 如果是单trials，则每轮就是每个trials 如果是d2-1trials 则直接每轮就是不用当前trials
                %其余情况提供随机数来生成训练矩阵和测试矩阵
                if (num_of_trials==1)
                    seq1=run;
                elseif (num_of_trials==d5-1)
                    seq1=[1:d5];
                    seq1(run)=[];
                else
                    % leave-one-run-out cross-validation
                    % Randomly select the trials for training
                    isOK=0;
                    while (isOK==0)
                        seq0=randperm(seed,d5);
                        seq1=seq0(1:num_of_trials);
                        seq1=sort(seq1);
                        if isempty(find(sum((seq1'*ones(1,d5)-seq_0').^2)==0))
                            isOK=1;
                        end
                    end
                end
                idx_traindata=seq1; % index of the training trials
                idx_testdata=1:d5; 
                idx_testdata(seq1)=[];% index of the testing trials

                seq_2=zeros(d5,Nb);
                if (Nb==1)
                    seq2=run;
                elseif (Nb==d5-1)
                    seq2=[1:d5];
                    seq2(run)=[];
                else
                    isOK=0;
                    while (isOK==0)
                        seq0=randperm(seed,d5);
                        seq2=seq0(1:Nb);
                        seq2=sort(seq2);
                        if isempty(find(sum((seq2'*ones(1,d5)-seq_2').^2)==0))
                            isOK=1;
                        end
                    end
                end
                idx_slectdata=seq2; % index of the 低频 slect trials

                % Alternating Least Square (Find the impulse response and the spatial filter
                % simultaneously

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%   My_self    
                %有个问题，要不要取当前数据长度？还是等最后
                for sub_band=1:num_of_subbands 
                    n_ch=d2;
                    Wz=[];
                    for jj=1:length(Freq2)
                        SSVEPdata3(:,1:1:sig_len+num_of_delay-1,:,jj)=mean(subband_signal(sub_band).SSVEPdata2(:,1:sig_len+num_of_delay-1,idx_traindata,jj),3);
                        X_tem=reshape(SSVEPdata3(:,1:sig_len+num_of_delay-1,:,jj),d2,[]);
                        if flag==1
                            X_tem=X_tem-mean(X_tem,2)*ones(1,length(X_tem));
                            X_tem=X_tem./(std(X_tem')'*ones(1,length(X_tem)));
                        end

                        for num_na=1:Na
                            X_M=reshape(mean(subband_signal(sub_band).SSVEPdata1(:,1:sig_len+num_of_delay-1,idx_slectdata(num_na:Nb),jj),3),d2,[]);%取jj刺激的第num_na个低频数据
                            if flag==1
                                X_M=X_M-mean(X_M,2)*ones(1,length(X_M));
                                X_M=X_M./(std(X_M')'*ones(1,length(X_M)));
                            end

                            w0_old=randn(n_ch,n_ch);%n_ch是通道数，这里随机生成W
                            e_old=norm(X_tem - w0_old * X_M);%根据当前的W最小二乘的差
                            w0_new = X_tem * X_M' * inv(X_M * X_M');%近似解
                            e_new=norm(X_tem - w0_new * X_M);%根据当前的W最小二乘的差
                            SSVEPdata5(:,1:sig_len+num_of_delay-1,num_na,jj)=w0_new * X_M;%9*50  1:sig_len+num_of_delay-1
                        end
                        %这里已经生成了对齐后的4个新数据了，下一步就是利用新数据去训练W空间滤波器
                        subband_signal(sub_band).SSVEPdata6(:,1:sig_len+num_of_delay-1,:,jj) = cat(3, subband_signal(sub_band).SSVEPdata2(:,1:sig_len+num_of_delay-1,idx_traindata,jj), SSVEPdata5(:,1:sig_len+num_of_delay-1,:,jj));

                    end
                end

 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%   TRCA    
                for sub_band=1:num_of_subbands
                    Wz=[];
                    for jj=1:length(Freq2)
                        trca_X2=[];
                        trca_X1=zeros(d2,sig_len);%通道数*数据长度
                        for tr=1:num_of_trials
                            X0=reshape(subband_signal(sub_band).SSVEPdata2(:,1:sig_len,idx_traindata(tr),jj),d2,sig_len);
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,length(X0));
                                X0=X0./(std(X0')'*ones(1,length(X0)));
                            end
                            trca_X1=trca_X1+X0;
                            trca_X2=[trca_X2;X0'];
                        end
                        S=trca_X1*trca_X1'-trca_X2'*trca_X2;
                        Q=trca_X2'*trca_X2;
                        [eig_v1,eig_d1]=eig(Q\S);
                        [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                        eig_vec=eig_v1(:,sort_idx);
                        Wz=[Wz eig_vec(:,1)];
                    end
                    subband_signal(sub_band).Wx0_eTRCA=Wz;
                end    

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%    My_self_TRCA       
                %有个问题，要不要取当前数据长度？还是等最后
                for sub_band=1:num_of_subbands 
                    Wz=[];
                    for jj=1:length(Freq2)
                        trca_X2=[];
                        trca_X1=zeros(d2,sig_len);%通道数*数据长度
                        for tr=1:(num_of_trials+Na)
                            X0=reshape(subband_signal(sub_band).SSVEPdata6(:,1:sig_len,tr,jj),d2,sig_len);
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,length(X0));
                                X0=X0./(std(X0')'*ones(1,length(X0)));
                            end
                            trca_X1=trca_X1+X0;
                            trca_X2=[trca_X2;X0'];
                        end
                        S=trca_X1*trca_X1'-trca_X2'*trca_X2;
                        Q=trca_X2'*trca_X2;
                        [eig_v1,eig_d1]=eig(Q\S);
                        [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                        eig_vec=eig_v1(:,sort_idx);
                        Wz=[Wz eig_vec(:,1)];
                    end
                    subband_signal(sub_band).Wx1_eTRCA=Wz;%增加基频信号后的TRCA空间滤波器
                end 

%%%%%%%%%%%%%%%%%%%%%%%%%%%  modified TRCA
                for sub_band=1:num_of_subbands
                    W_mTRCA=[];
                    trca_X1=zeros(d2,sig_len,length(Freq2));
                    trca_X2=zeros(d2,sig_len*num_of_trials,length(Freq2));
                    for kk=1:length(Freq2)
                        for tr=1:num_of_trials
                            X0=reshape(subband_signal(sub_band).SSVEPdata2(:,1:sig_len,idx_traindata(tr),kk),d2,sig_len);
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,length(X0));
                                X0=X0./(std(X0')'*ones(1,length(X0)));
                            end
                            trca_X1(:,:,kk)=trca_X1(:,:,kk)+X0;
                            trca_X2(:,(tr-1)*sig_len+1:tr*sig_len,kk)=X0;
                        end
                    end
                    for jj=1:length(Freq2)    
                        S1=trca_X1(:,:,jj)*trca_X1(:,:,jj)'-trca_X2(:,:,jj)*trca_X2(:,:,jj)'; 
                        Q1=trca_X2(:,:,jj)*trca_X2(:,:,jj)';    
                        
                        Q0=zeros(size(Q));
                        S0=zeros(size(S));
                        for kk=1:length(Freq2)
                            if kk==jj
                            else
                                S0=S0+trca_X1(:,:,jj)*trca_X1(:,:,kk)'+trca_X1(:,:,kk)*trca_X1(:,:,jj)';                                                    
                                Q0=Q0+trca_X2(:,:,kk)*trca_X2(:,:,kk)';
                            end
                        end
                        S=2*S1-S0/(length(Freq2)-1);
                        Q=(Q1+Q0/(length(Freq2)-1))/2;
                        
                        [eig_v1,eig_d1]=eig(Q\S);
                        [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                        eig_vec=eig_v1(:,sort_idx);
                        W_mTRCA=[W_mTRCA eig_vec(:,1)];
                    end
                    subband_signal(sub_band).Wx0_mTRCA=W_mTRCA;
                end    

%%%%%%%%%%%%%%%%%%%%%%%%%%%  My_self_modified TRCA
                for sub_band=1:num_of_subbands
                    W_mTRCA=[];
                    trca_X1=zeros(d2,sig_len,length(Freq2));
                    trca_X2=zeros(d2,sig_len*(num_of_trials+Na),length(Freq2));
                    for kk=1:length(Freq2)
                        for tr=1:(num_of_trials+Na)
                            X0=reshape(subband_signal(sub_band).SSVEPdata6(:,1:sig_len,tr,kk),d2,sig_len);
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,length(X0));
                                X0=X0./(std(X0')'*ones(1,length(X0)));
                            end
                            trca_X1(:,:,kk)=trca_X1(:,:,kk)+X0;
                            trca_X2(:,(tr-1)*sig_len+1:tr*sig_len,kk)=X0;
                        end
                    end
                    for jj=1:length(Freq2)    
                        S1=trca_X1(:,:,jj)*trca_X1(:,:,jj)'-trca_X2(:,:,jj)*trca_X2(:,:,jj)'; 
                        Q1=trca_X2(:,:,jj)*trca_X2(:,:,jj)';    

                        Q0=zeros(size(Q));
                        S0=zeros(size(S));
                        for kk=1:length(Freq2)
                            if kk==jj
                            else
                                S0=S0+trca_X1(:,:,jj)*trca_X1(:,:,kk)'+trca_X1(:,:,kk)*trca_X1(:,:,jj)';                                                    
                                Q0=Q0+trca_X2(:,:,kk)*trca_X2(:,:,kk)';
                            end
                        end
                        S=2*S1-S0/(length(Freq2)-1);
                        Q=(Q1+Q0/(length(Freq2)-1))/2;

                        [eig_v1,eig_d1]=eig(Q\S);
                        [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                        eig_vec=eig_v1(:,sort_idx);
                        W_mTRCA=[W_mTRCA eig_vec(:,1)];
                    end
                    subband_signal(sub_band).Wx1_mTRCA=W_mTRCA;
                end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  TRCA-R
                for sub_band=1:num_of_subbands
                    W_TRCAR=[];
                    for jj=1:length(Freq2)  
                        trca_X=[];
                        if (TRCAwithRef==1)
                            Ref=ref_signal_nh(Freq2(jj),Fs,0,sig_len,num_of_harmonics);
                            [Q_ref1,R_ref1]=qr(Ref',0);
                            ref_matrix=Q_ref1*Q_ref1';
                        else
                            ref_matrix=eye(sig_len);
                        end

                        LL=repmat(ref_matrix,num_of_trials);
                        
                        if (num_of_trials==5)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix);
                        elseif (num_of_trials==4)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix,ref_matrix);
                        elseif (num_of_trials==3)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix);
                        elseif (num_of_trials==2)
                            LL=LL-blkdiag(ref_matrix,ref_matrix);
                        else
                        end
                        
                        for tr=1:num_of_trials
                            X0=reshape(subband_signal(sub_band).SSVEPdata2(:,1:sig_len,idx_traindata(tr),jj),d2,sig_len);
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,length(X0));
                                X0=X0./(std(X0')'*ones(1,length(X0)));
                            end
                            trca_X=[trca_X;X0'];
                        end
                        S=trca_X'*LL*trca_X;
                        Q=trca_X'*trca_X;
                        [eig_v1,eig_d1]=eig(Q\S);
                        [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                        eig_vec=eig_v1(:,sort_idx);
                        W_TRCAR=[W_TRCAR eig_vec(:,1)];
                    end
                    subband_signal(sub_band).Wx0_RTRCA=W_TRCAR;                    
                end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  My_self_TRCA-R
                for sub_band=1:num_of_subbands
                    W_TRCAR=[];
                    for jj=1:length(Freq2)  
                        trca_X=[];
                        if (TRCAwithRef==1)
                            Ref=ref_signal_nh(Freq2(jj),Fs,0,sig_len,num_of_harmonics);
                            [Q_ref1,R_ref1]=qr(Ref',0);
                            ref_matrix=Q_ref1*Q_ref1';
                        else
                            ref_matrix=eye(sig_len);
                        end
                        %
                        new_num_of_trials = (num_of_trials+Na);
                        LL=repmat(ref_matrix,new_num_of_trials);
                        if (new_num_of_trials==10)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix);
                        elseif (new_num_of_trials==9)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix);
                        elseif (new_num_of_trials==8)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix);
                        elseif (new_num_of_trials==7)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix);
                        elseif (new_num_of_trials==6)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix);
                        elseif (new_num_of_trials==5)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix,ref_matrix,ref_matrix);
                        elseif (new_num_of_trials==4)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix,ref_matrix);
                        elseif (new_num_of_trials==3)
                            LL=LL-blkdiag(ref_matrix,ref_matrix,ref_matrix);
                        elseif (new_num_of_trials==2)
                            LL=LL-blkdiag(ref_matrix,ref_matrix);
                        else
                        end
                        
                        for tr=1:(num_of_trials+Na)
                            X0=reshape(subband_signal(sub_band).SSVEPdata6(:,1:sig_len,tr,jj),d2,sig_len);
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,length(X0));
                                X0=X0./(std(X0')'*ones(1,length(X0)));
                            end
                            trca_X=[trca_X;X0'];
                        end
                        S=trca_X'*LL*trca_X;
                        Q=trca_X'*trca_X;
                        [eig_v1,eig_d1]=eig(Q\S);
                        [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                        eig_vec=eig_v1(:,sort_idx);
                        W_TRCAR=[W_TRCAR eig_vec(:,1)];
                    end
                    subband_signal(sub_band).Wx1_RTRCA=W_TRCAR;                    
                end    

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  escTRCA
                for sub_band=1:num_of_subbands
                    for jj=1:length(Freq2)  
                        % current reference
                        ref1_now=ref_signal_nh(Freq2(jj),Fs,0,sig_len,num_of_harmonics);
                        % scTRCA
                        scTRCA_X1=[];
                        scTRCA_X2=[];
                        for tr=1:num_of_trials
                            X0=reshape(subband_signal(sub_band).SSVEPdata2(:,1:sig_len,idx_traindata(tr),jj),d2,sig_len);
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,length(X0));
                                X0=X0./(std(X0')'*ones(1,length(X0)));
                            end
                            scTRCA_X1=[scTRCA_X1,X0];
                            scTRCA_X2(:,:,tr)=X0;
                        end
                        XXa{1}=scTRCA_X1;
                        XXa{2}=ref1_now;
                        XXb{1}=scTRCA_X2;
                        XXb{2}=ref1_now;
                        % wn
                        wn = scTRCA(XXa, XXb);
                        W_scTRCA0(sub_band).w1(:, jj) = wn(1:Nchannel, :);
                        W_scTRCA0(sub_band).w2(:, jj) = wn(Nchannel+1:end, :);
                    end
                end                
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  My_self_escTRCA
                for sub_band=1:num_of_subbands
                    for jj=1:length(Freq2)  
                        % current reference
                        ref1_now=ref_signal_nh(Freq2(jj),Fs,0,sig_len,num_of_harmonics);
                        % scTRCA
                        scTRCA_X1=[];
                        scTRCA_X2=[];
                        for tr=1:(num_of_trials+Na)
                            X0=reshape(subband_signal(sub_band).SSVEPdata6(:,1:sig_len,tr,jj),d2,sig_len);
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,length(X0));
                                X0=X0./(std(X0')'*ones(1,length(X0)));
                            end
                            scTRCA_X1=[scTRCA_X1,X0];
                            scTRCA_X2(:,:,tr)=X0;
                        end
                        XXa{1}=scTRCA_X1;
                        XXa{2}=ref1_now;
                        XXb{1}=scTRCA_X2;
                        XXb{2}=ref1_now;
                        % wn
                        wn = scTRCA(XXa, XXb);
                        W_scTRCA1(sub_band).w1(:, jj) = wn(1:Nchannel, :);
                        W_scTRCA1(sub_band).w2(:, jj) = wn(Nchannel+1:end, :);
                    end
                end   

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  PRCA
            % 是否选择相位对齐
                for sub_band=1:num_of_subbands
                    Wz = [];
                    subband_signal(sub_band).new_period_tempalte_0 = zeros(length(Freq2),d2,sig_len);
                    for jj = 1:length(Freq2)
                        new_period_data = [];
                        for tr = 1:num_of_trials
                            training_data = reshape(subband_signal(sub_band).SSVEPdata2(:,1:sig_len,idx_traindata(tr),jj),d2,sig_len);
                            if flag==1
                                training_data = training_data-mean(training_data,2)*ones(1,length(training_data));
                                training_data = training_data./(std(training_data')'*ones(1,length(training_data)));
                            end
    
                            %% 非相位对齐方法
                            Pn = floor(size(training_data,2)*Freq2(jj)/Fs);% 周期数
                            Ln = floor(Fs/(Freq2(jj)));% 每个周期的采样点数
                            % 构建三维张量
                            new_period_data_1 = zeros(size(training_data,1),Ln,Pn);
                            for pp = 1:Pn
                                new_period_data_1(:,:,pp) = training_data(:,1+(pp-1)*Ln:pp*Ln);
                            end
                            new_period_data = cat(3,new_period_data,new_period_data_1);
                        end
                        % 单周期模板平均化处理
                        new_period_template_1 = squeeze(mean(new_period_data,3));
                        l = sig_len- floor(sig_len/Ln)* Ln;
                        new_period_template_2 = new_period_template_1(:,1:l);
                        new_period_1 = [];
                        % for pp = 1:floor(size(training_data,2)/Ln)
                        for pp = 1:floor(sig_len/Ln)
                            new_period_1 = [new_period_1,new_period_template_1];
                        end
                        new_period_template = [new_period_1,new_period_template_2];
                        subband_signal(sub_band).new_period_tempalte_0(jj,:,:) = new_period_template;
                        % PRCA空间滤波器获取
                        trca_X2=[];
                        trca_X1=zeros((size(training_data,1)),Ln);
                        % 获取实际训练样本的协方差矩阵
                        for tr=1:size(new_period_data,3)
                            X0=squeeze(new_period_data(:,:,tr));
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,size(X0,2));%这里有个BUG，高频的时候，这里最长的数组维度不一定是第二个了
                                X0=X0./(std(X0')'*ones(1,size(X0,2)));
                            end
                            trca_X1=trca_X1+X0;
                            trca_X2=[trca_X2;X0'];
                        end
                        % 空间滤波器求解
                        S=trca_X1*trca_X1'- trca_X2'*trca_X2;
                        Q=trca_X2'*trca_X2;
                        [eig_v1,eig_d1]=eig(Q\S);
                        [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                        eig_vec=eig_v1(:,sort_idx);
                        Wz=[Wz eig_vec(:,1)];
                        % end  
                    end
                    subband_signal(sub_band).Wz_ePRCA0 = Wz;
                end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  My_self_PRCA
            % 是否选择相位对齐
                for sub_band=1:num_of_subbands
                    Wz = [];
                    subband_signal(sub_band).new_period_tempalte_1 = zeros(length(Freq2),d2,sig_len);
                    for jj = 1:length(Freq2)
                        new_period_data = [];
                        for tr = 1:(num_of_trials+Na)
                            training_data = reshape(subband_signal(sub_band).SSVEPdata6(:,1:sig_len,tr,jj),d2,sig_len);
                            if flag==1
                                training_data = training_data-mean(training_data,2)*ones(1,length(training_data));
                                training_data = training_data./(std(training_data')'*ones(1,length(training_data)));
                            end
                            %% 非相位对齐方法
                            Pn = floor(size(training_data,2)*Freq2(jj)/Fs);% 周期数
                            Ln = floor(Fs/(Freq2(jj)));% 每个周期的采样点数
                            % 构建三维张量
                            new_period_data_1 = zeros(size(training_data,1),Ln,Pn);
                            for pp = 1:Pn
                                new_period_data_1(:,:,pp) = training_data(:,1+(pp-1)*Ln:pp*Ln);
                            end
                            new_period_data = cat(3,new_period_data,new_period_data_1);
                        end
                        % 单周期模板平均化处理
                        new_period_template_1 = squeeze(mean(new_period_data,3));
                        l = sig_len- floor(sig_len/Ln)* Ln;
                        new_period_template_2 = new_period_template_1(:,1:l);
                        new_period_1 = [];
                        % for pp = 1:floor(size(training_data,2)/Ln)
                        for pp = 1:floor(sig_len/Ln)
                            new_period_1 = [new_period_1,new_period_template_1];
                        end
                        new_period_template = [new_period_1,new_period_template_2];
                        subband_signal(sub_band).new_period_tempalte_1(jj,:,:) = new_period_template;
                        % PRCA空间滤波器获取
                        trca_X2=[];
                        trca_X1=zeros((size(training_data,1)),Ln);
                        % 获取实际训练样本的协方差矩阵
                        for tr=1:size(new_period_data,3)
                            X0=squeeze(new_period_data(:,:,tr));
                            if flag==1
                                X0=X0-mean(X0,2)*ones(1,size(X0,2));%这里有个BUG，高频的时候，这里最长的数组维度不一定是第二个了
                                X0=X0./(std(X0')'*ones(1,size(X0,2)));
                            end
                            trca_X1=trca_X1+X0;
                            trca_X2=[trca_X2;X0'];
                        end
                        % 空间滤波器求解
                        S=trca_X1*trca_X1'- trca_X2'*trca_X2;
                        Q=trca_X2'*trca_X2;
                        [eig_v1,eig_d1]=eig(Q\S);
                        [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                        eig_vec=eig_v1(:,sort_idx);
                        Wz=[Wz eig_vec(:,1)];
                        % end  
                    end
                    subband_signal(sub_band).Wz_ePRCA1 = Wz;
                end 
  
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%   TDCA
                for sub_band=1:num_of_subbands
                    for jj=1:length(Freq2)
                        Ref=ref_signal_nh(Freq2(jj),Fs,0,sig_len,num_of_harmonics);
                        [Q_ref1,R_ref1]=qr(Ref',0);
                        P=Q_ref1*Q_ref1';
                        for tr=1:num_of_trials
                            traindata_1a=[];
                            for dn=1:num_of_delay
                                traindata=reshape(subband_signal(sub_band).SSVEPdata2(:,[dn:sig_len+dn-1],idx_traindata(tr),jj),d2,sig_len);
                                traindata=traindata-mean(traindata,2)*ones(1,length(traindata));
                                traindata=traindata./(std(traindata')'*ones(1,length(traindata)));
                                traindata_1a=[traindata_1a;traindata];
                            end
                            traindata_1a_P=traindata_1a*P;
                            traindata_1a_P=traindata_1a_P-mean(traindata_1a_P,2)*ones(1,size(traindata_1a_P,2));
                            traindata_1a_P=traindata_1a_P./(std(traindata_1a_P')'*ones(1,size(traindata_1a_P,2)));
                            Xa(:,:,tr,jj)=[traindata_1a traindata_1a_P];
                        end
                        Xa_train0(:,:,jj,sub_band)=mean(Xa(:,:,:,jj),3);
                    end
    
                    Sb=zeros(num_of_delay*d2);
                    Sw=zeros(num_of_delay*d2);
                    for jj=1:length(Freq2)
                        for tr=1:num_of_trials
                            if length(idx_traindata)==1
                                X_tmp=Xa(:,:,tr,jj);
                            else
                                X_tmp=Xa(:,:,tr,jj)-mean(Xa(:,:,:,jj),3);
                            end
                            Sw=Sw+X_tmp*X_tmp'/length(idx_traindata);
                        end
                        tmp=mean(Xa(:,:,:,jj),3)-mean(mean(Xa,4),3);
                        Sb=Sb+tmp*tmp'/length(Freq2);
                    end
    
                    [eig_v1,eig_d1]=eig(Sw\Sb);
                    [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                    eig_vec=eig_v1(:,sort_idx(1:num_of_k));
                    subband_signal(sub_band).Wx0_TDCA=eig_vec;
                end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  My_self_TDCA     
                %有个问题，要不要取当前数据长度？还是等最后
                for sub_band=1:num_of_subbands 
                    Wz=[];
                    for jj=1:length(Freq2)
                        Ref=ref_signal_nh(Freq2(jj),Fs,0,sig_len,num_of_harmonics);
                        [Q_ref1,R_ref1]=qr(Ref',0);
                        P=Q_ref1*Q_ref1';
                        for tr=1:(num_of_trials+Na)
                            traindata_1a=[];
                            for dn=1:num_of_delay
                                traindata=reshape(subband_signal(sub_band).SSVEPdata6(:,[dn:sig_len+dn-1],tr,jj),d2,sig_len);
                                traindata=traindata-mean(traindata,2)*ones(1,length(traindata));
                                traindata=traindata./(std(traindata')'*ones(1,length(traindata)));
                                traindata_1a=[traindata_1a;traindata];
                            end
                            traindata_1a_P=traindata_1a*P;
                            traindata_1a_P=traindata_1a_P-mean(traindata_1a_P,2)*ones(1,size(traindata_1a_P,2));
                            traindata_1a_P=traindata_1a_P./(std(traindata_1a_P')'*ones(1,size(traindata_1a_P,2)));
                            Xa(:,:,tr,jj)=[traindata_1a traindata_1a_P];
                        end
                        Xa_train1(:,:,jj,sub_band)=mean(Xa(:,:,:,jj),3);
                    end
                    Sb=zeros(num_of_delay*d2);
                    Sw=zeros(num_of_delay*d2);
                    for jj=1:length(Freq2)
                        for tr=1:(num_of_trials+Na)
                            if length(idx_traindata)==1
                                X_tmp=Xa(:,:,tr,jj);
                            else
                                X_tmp=Xa(:,:,tr,jj)-mean(Xa(:,:,:,jj),3);
                            end
                            Sw=Sw+X_tmp*X_tmp'/(num_of_trials+Na);
                        end
                        tmp=mean(Xa(:,:,:,jj),3)-mean(mean(Xa,4),3);
                        Sb=Sb+tmp*tmp'/length(Freq2);
                    end
    
                    [eig_v1,eig_d1]=eig(Sw\Sb);
                    [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                    eig_vec=eig_v1(:,sort_idx(1:num_of_k));
                    subband_signal(sub_band).Wx1_TDCA=eig_vec;
                end

% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%   Same_TDCA_TRCA       
%                 %有个问题，要不要取当前数据长度？还是等最后
% 
%                 % 获取每个子代对应的正余弦参考模板的谐波数
%                 subband_number = zeros(num_of_subbands,length(Freq2));
%                 for k = 1:num_of_subbands
%                     Nh = 1;
%                     for tg = 1:length(Freq2)
%                         f_cut = Freq2(tg) * k;
%                         while((Freq2(tg) * Nh<f_cut))
%                             Nh = Nh + 1;
%                             % subband_number(k,tg) = Nh;
%                         end 
%                         subband_number(6-k,tg) = Nh;
%                         Nh = 1;
%                     end
%                 end
% 
%                  %% 数据增强，增强数量为4
%                  generation_number = Na;
%                  noise_intensity = 0.05;
% 
%                 for sub_band=1:num_of_subbands 
%                     n_ch=d2;
%                     Wz=[];
%                     for jj=1:length(Freq2)
%                         SSVEPdata3(:,1:1:sig_len+num_of_delay-1,:,jj)=mean(subband_signal(sub_band).SSVEPdata2(:,1:sig_len+num_of_delay-1,idx_traindata,jj),3);
%                         source_template_signal=reshape(SSVEPdata3(:,1:sig_len+num_of_delay-1,:,jj),d2,[]);
%                         % 获取源域信号中的正余弦参考模板
%                          % Nh_paremeter = subband_number(sub_band,jj);
%                          Nh_paremeter = 2;
%                          ref_target = generation_sin_cos_template(Freq2(jj),sig_len+num_of_delay-1,Fs,0,Nh_paremeter);%$
%                          mix_martic = source_template_signal * ref_target' * inv(ref_target * ref_target');
%                          % 重构SSVEP成分信号
%                          constrcut_signal = mix_martic * ref_target;
%                          % 计算重构SSVEP成分部分的均值和方差?或者原始信号的均值和方差
%                          constrcut_signal_var = var(constrcut_signal,0,2);
%                          % 生成协方差矩阵？或者换randn函数来添加高斯白噪声
%                          cover_martic = diag(constrcut_signal_var);
% 
% 
%                         Ref=ref_signal_nh(Freq2(jj),Fs,0,sig_len,num_of_harmonics);
%                         [Q_ref1,R_ref1]=qr(Ref',0);
%                         P=Q_ref1*Q_ref1';
% 
%                         for number = 1:generation_number
%                             % 产生均值为 0，方差为 cover_martic 的多元高斯白噪声
%                             mu = zeros(1,size(source_template_signal,1));
%                             Sigma = cover_martic;
%                             [px,py] = size(source_template_signal);
%                             noise = mvnrnd(mu,Sigma,py)';
%                             consruct_source_signal(:,:,number) = noise_intensity * noise + constrcut_signal;
%                             e_new=norm(source_template_signal - consruct_source_signal(:,:,number));%根据当前的W最小二乘的差
%                         end
%                         SSVEPdata5(:,1:sig_len+num_of_delay-1,:,jj) = consruct_source_signal;
%                         %这里已经生成了对齐后的4个新数据了，下一步就是利用新数据去训练W空间滤波器
%                         subband_signal(sub_band).SSVEPdata7(:,1:sig_len+num_of_delay-1,:,jj) = cat(3, subband_signal(sub_band).SSVEPdata2(:,1:sig_len+num_of_delay-1,idx_traindata,jj), SSVEPdata5(:,1:sig_len+num_of_delay-1,:,jj));
%                         trca_X2=[];
%                         trca_X1=zeros(d2,sig_len);%通道数*数据长度
% 
%                         for tr=1:(num_of_trials+Na)
%                             X0=reshape(subband_signal(sub_band).SSVEPdata7(:,1:sig_len,tr,jj),d2,sig_len);
%                             if flag==1
%                                 X0=X0-mean(X0,2)*ones(1,length(X0));
%                                 X0=X0./(std(X0')'*ones(1,length(X0)));
%                             end
%                             trca_X1=trca_X1+X0;
%                             trca_X2=[trca_X2;X0'];
% 
%                             traindata_1a=[];
%                             for dn=1:num_of_delay
%                                 traindata=reshape(subband_signal(sub_band).SSVEPdata7(:,[dn:sig_len+dn-1],tr,jj),d2,sig_len);
%                                 if flag==1
%                                     traindata=traindata-mean(traindata,2)*ones(1,length(traindata));
%                                     traindata=traindata./(std(traindata')'*ones(1,length(traindata)));
%                                 end
%                                 traindata_1a=[traindata_1a;traindata];
%                             end
%                             traindata_1a_P=traindata_1a*P;
%                             if flag==1
%                                 traindata_1a_P=traindata_1a_P-mean(traindata_1a_P,2)*ones(1,size(traindata_1a_P,2));
%                                 traindata_1a_P=traindata_1a_P./(std(traindata_1a_P')'*ones(1,size(traindata_1a_P,2)));
%                             end
%                             Xa(:,:,tr,jj)=[traindata_1a traindata_1a_P];
%                         end
%                         S=trca_X1*trca_X1'-trca_X2'*trca_X2;
%                         Q=trca_X2'*trca_X2;
%                         [eig_v1,eig_d1]=eig(Q\S);
%                         [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
%                         eig_vec=eig_v1(:,sort_idx);
%                         Wz=[Wz eig_vec(:,1)];
% 
%                         Xa_train2(:,:,jj,sub_band)=mean(Xa(:,:,:,jj),3);
%                     end
%                     subband_signal(sub_band).Wx2_eTRCA=Wz;%增加基频信号后的TRCA空间滤波器
% 
%                     Sb=zeros(num_of_delay*d2);
%                     Sw=zeros(num_of_delay*d2);
%                     for jj=1:length(Freq2)
%                         for tr=1:(num_of_trials+Na)
%                             if length(idx_traindata)==1
%                                 X_tmp=Xa(:,:,tr,jj);
%                             else
%                                 X_tmp=Xa(:,:,tr,jj)-mean(Xa(:,:,:,jj),3);
%                             end
%                             Sw=Sw+X_tmp*X_tmp'/(num_of_trials+Na);
%                         end
%                         tmp=mean(Xa(:,:,:,jj),3)-mean(mean(Xa,4),3);
%                         Sb=Sb+tmp*tmp'/length(Freq2);
%                     end
% 
%                     [eig_v1,eig_d1]=eig(Sw\Sb);
%                     [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
%                     eig_vec=eig_v1(:,sort_idx(1:num_of_k));
%                     subband_signal(sub_band).Wx2_TDCA=eig_vec;
%                 end


                for i=1:length(Freq2)%生成模版信号
                    for sub_band=1:num_of_subbands
                        subband_signal(sub_band).templates_target1(i,:,1:sig_len)=mean(subband_signal(sub_band).SSVEPdata6(:,1:sig_len,:,i),3); %添加基频信息模版
                        subband_signal(sub_band).templates_target0(i,:,1:sig_len)=mean(subband_signal(sub_band).SSVEPdata2(:,1:sig_len,idx_traindata(1:num_of_trials),i),3);  %原始信号模版
                        % subband_signal(sub_band).templates_target3(i,:,1:sig_len)=mean(subband_signal(sub_band).SSVEPdata7(:,1:sig_len,:,i),3); %添加SAME信息模版
                    end
                end
                
                %%%%%%%%%%%开始测试


                  for i=1:1:d4           %刺激
                     for sub_band=1:num_of_subbands
                        %% 切比雪夫滤波器参数
                        % Chebyshev Type I filter design（8-90HZ带通滤波）
                        %Wp1 = [(sub_band*Freq2(i))/(Fs/2) 90/(Fs/2)];  %指定了带通滤波器的通带边界频率范围，单位为 Hz。Fs/2 表示 Nyquist 频率，即采样频率的一半。
                        %Ws1 = [(sub_band*Freq2(i)-2)/(Fs/2) 100/(Fs/2)];   %指定了带通滤波器的阻带边界频率范围，单位为 Hz。这里的 (8*k-2) 和 100 是经验性的选择，可以根据具体需求进行调整。
                        Wp1 = [(sub_band*20)/(Fs/2) 90/(Fs/2)];  %指定了带通滤波器的通带边界频率范围，单位为 Hz。Fs/2 表示 Nyquist 频率，即采样频率的一半。
                        Ws1 = [(sub_band*20-2)/(Fs/2) 100/(Fs/2)];   %指定了带通滤波器的阻带边界频率范围，单位为 Hz。这里的 (8*k-2) 和 100 是经验性的选择，可以根据具体需求进行调整。
                        % 这里测试了用陈老师的FB设计方法不如直接用倍频设计
            
                        [N,Wn] = cheb1ord(Wp1,Ws1,3,40);  %使用切比雪夫 Type I 方法设计滤波器的阶数 N 和归一化截止频率 Wn。参数 3 表示滤波器的通带波纹为 3 dB，参数 40 表示阻带衰减为 40 dB。
                        [bpB1,bpA1] = cheby1(N,0.5,Wn);
                
                        for j=1:1:d5        %trials
                            y1=reshape(eeg1(:,:,:,i,j),d2,d3);
                            y2=reshape(eeg2(:,:,:,i,j),d2,d3);           
                            for ch_no=1:d2  %通道
                                tmp1=filtfilt(bpB1,bpA1,y1(ch_no,:));
                                tmp2=filtfilt(bpB1,bpA1,y2(ch_no,:));
                                % y_sb_1 = resample(tmp1,1000,Fs);
                                % y_sb_2 = resample(tmp2,1000,Fs);
                                % y_sb1(ch_no,:) = y_sb_1;
                                % y_sb2(ch_no,:) = y_sb_2;
            
                                y_sb1(ch_no,:) = tmp1;
                                y_sb2(ch_no,:) = tmp2;
                                %原来eeg留下了535个采样点，每个子带都把第一个0.14秒数据剔除掉，因此保留了1250点
                            end
                            subband_signal(sub_band).TESTdata1(:,:,j,i)=reshape(y_sb1,d2,length(y_sb1),1,1);
                            subband_signal(sub_band).TESTdata2(:,:,j,i)=reshape(y_sb2,d2,length(y_sb2),1,1);
            
                        end
                     end
                 end

                seq=randperm(seed,length(Freq2));%生成一个测试刺激信号数量的随机数，随机测试。
                test_signal=zeros(d2,sig_len);
                % subband_signal = PRCA_training(num_of_subbands,length(Freq2),subband_signal,idx_traindata,sig_len,Freq2,Fs,1,9);
                for run_trials = 1:d5-num_of_trials   
                    for test_fri=1:length(seq)
                        for sub_band=1:num_of_subbands
                            test_signal=subband_signal(sub_band).TESTdata2(:,1:sig_len,idx_testdata(run_trials),seq(test_fri));
                            if flag==1
                                test_signal=test_signal-mean(test_signal,2)*ones(1,length(test_signal));
                                test_signal=test_signal./(std(test_signal')'*ones(1,length(test_signal))); 
                            end
                            for jia = 1:length(Freq1)%对所有刺激进行遍历
                                template0=reshape(subband_signal(sub_band).templates_target0(jia,:,1:sig_len),d2,sig_len);
                                if flag==1
                                    template0=template0-mean(template0,2)*ones(1,length(template0));
                                    template0=template0./(std(template0')'*ones(1,length(template0)));
                                end
                                cr1=corrcoef(subband_signal(sub_band).Wx0_eTRCA'*test_signal,subband_signal(sub_band).Wx0_eTRCA'*template0);
                                TRCAR0(sub_band,jia)=cr1(1,2);%TRCA

    
                                template1=reshape(subband_signal(sub_band).templates_target1(jia,:,1:sig_len),d2,sig_len);
                                if flag==1
                                    template1=template1-mean(template1,2)*ones(1,length(template1));
                                    template1=template1./(std(template1')'*ones(1,length(template1)));
                                end
                                cr2=corrcoef(subband_signal(sub_band).Wx1_eTRCA'*test_signal,subband_signal(sub_band).Wx1_eTRCA'*template1);
                                TRCAR1(sub_band,jia)=cr2(1,2);%My_self_TRCA


                                cr3=corrcoef(subband_signal(sub_band).Wx0_mTRCA'*test_signal,subband_signal(sub_band).Wx0_mTRCA'*template0);
                                MTRCAR0(sub_band,jia)=cr3(1,2);%MTRCA

                                cr4=corrcoef(subband_signal(sub_band).Wx1_mTRCA'*test_signal,subband_signal(sub_band).Wx1_mTRCA'*template1);
                                MTRCAR1(sub_band,jia)=cr4(1,2);%My_self_MTRCA

                                cr5=corrcoef(subband_signal(sub_band).Wx0_RTRCA'*test_signal,subband_signal(sub_band).Wx0_RTRCA'*template0);
                                RTRCAR0(sub_band,jia)=cr5(1,2);%TRCA-R

                                cr6=corrcoef(subband_signal(sub_band).Wx1_RTRCA'*test_signal,subband_signal(sub_band).Wx1_RTRCA'*template1);
                                RTRCAR1(sub_band,jia)=cr6(1,2);%My_self_TRCA-R

                                ref1=ref_signal_nh(Freq2(jia),Fs,0,sig_len,num_of_harmonics);
                                dr1=corrcoef((W_scTRCA0(sub_band).w1' * test_signal),(W_scTRCA0(sub_band).w2' * ref1));
                                dr2=corrcoef((W_scTRCA0(sub_band).w1' * test_signal),(W_scTRCA0(sub_band).w1' * template0));
                                scTRCAR0(sub_band,jia)=sign(dr1(1,2))*dr1(1,2)^2+sign(dr2(1,2))*dr2(1,2)^2;%SCTRCA

                                dr1=corrcoef((W_scTRCA1(sub_band).w1' * test_signal),(W_scTRCA1(sub_band).w2' * ref1));
                                dr2=corrcoef((W_scTRCA1(sub_band).w1' * test_signal),(W_scTRCA1(sub_band).w1' * template1));
                                scTRCAR1(sub_band,jia)=sign(dr1(1,2))*dr1(1,2)^2+sign(dr2(1,2))*dr2(1,2)^2;%My_self_SCTRCA

                                template2=reshape(subband_signal(sub_band).new_period_tempalte_0(jia,:,1:sig_len),d2,sig_len);
                                if flag==1
                                    template2=template2-mean(template2,2)*ones(1,length(template2));
                                    template2=template2./(std(template2')'*ones(1,length(template2)));
                                end
                                cr4=corrcoef(subband_signal(sub_band).Wz_ePRCA0'*test_signal,subband_signal(sub_band).Wz_ePRCA0'*template2);
                                EPRCA0(sub_band,jia)=cr4(1,2);%EPRCA的信号

                                template3=reshape(subband_signal(sub_band).new_period_tempalte_1(jia,:,[1:sig_len]),d2,sig_len);
                                if flag==1
                                    template3=template3-mean(template3,2)*ones(1,length(template3));
                                    template3=template3./(std(template3')'*ones(1,length(template3)));
                                end
                                cr2=corrcoef(subband_signal(sub_band).Wz_ePRCA1'*test_signal,subband_signal(sub_band).Wz_ePRCA1'*template3);
                                EPRCA1(sub_band,jia)=cr2(1,2);%My_self_EPRCA的信号



                                % template3=reshape(subband_signal(sub_band).templates_target3(jia,:,1:sig_len),d2,sig_len);
                                % if flag==1
                                %     template3=template3-mean(template3,2)*ones(1,length(template3));
                                %     template3=template3./(std(template3')'*ones(1,length(template3)));
                                % end
                                % cr5=corrcoef(subband_signal(sub_band).Wx2_eTRCA'*test_signal,subband_signal(sub_band).Wx2_eTRCA'*template3);
                                % TRCAR2(sub_band,jia)=cr5(1,2);%TRCA-SAME
                                

                                %===============TDCA==================
                                if (num_of_trials==1)
                                    % num_of_trials cannot be less than 2
                                    TDCAR0(sub_band,jia)=0;
                                else
                                    test_signal_1a=[];
                                    for dn=1:num_of_delay
                                        z=[test_signal(:,dn:end) zeros(length(ch_used),dn-1)];
                                        test_signal_1a=[test_signal_1a;z];
                                    end
    
                                    Ref=ref_signal_nh(Freq2(jia),Fs,0,sig_len,num_of_harmonics);
                                    [Q_ref1,R_ref1]=qr(Ref',0);
                                    P=Q_ref1*Q_ref1';
                                    test_signal_1a_P=test_signal_1a*P;
                                    Xb=[test_signal_1a test_signal_1a_P];
                                    W=subband_signal(sub_band).Wx0_TDCA;
                                    TDCAR0(sub_band,jia)=corr2(W'*Xb,W'*Xa_train0(:,:,jia,sub_band));
                                end
    
                                 %===============TDCA+My-self==================
                                if (num_of_trials==1)
                                    % num_of_trials cannot be less than 2
                                    TDCAR1(sub_band,jia)=0;
                                else
                                    test_signal_1a=[];
                                    for dn=1:num_of_delay
                                        z=[test_signal(:,dn:end) zeros(length(ch_used),dn-1)];
                                        test_signal_1a=[test_signal_1a;z];
                                    end
    
                                    Ref=ref_signal_nh(Freq2(jia),Fs,0,sig_len,num_of_harmonics);
                                    [Q_ref1,R_ref1]=qr(Ref',0);
                                    P=Q_ref1*Q_ref1';
                                    test_signal_1a_P=test_signal_1a*P;
                                    Xb=[test_signal_1a test_signal_1a_P];
                                    W=subband_signal(sub_band).Wx1_TDCA;
                                    TDCAR1(sub_band,jia)=corr2(W'*Xb,W'*Xa_train1(:,:,jia,sub_band));
                                end

                                % %===============TDCA+SAME==================
                                % if (num_of_trials==1)
                                %     % num_of_trials cannot be less than 2
                                %     TDCAR2(sub_band,jia)=0;
                                % else
                                %     test_signal_1a=[];
                                %     for dn=1:num_of_delay
                                %         z=[test_signal(:,dn:end) zeros(length(ch_used),dn-1)];
                                %         test_signal_1a=[test_signal_1a;z];
                                %     end
                                % 
                                %     Ref=ref_signal_nh(Freq2(jia),Fs,0,sig_len,num_of_harmonics);
                                %     [Q_ref1,R_ref1]=qr(Ref',0);
                                %     P=Q_ref1*Q_ref1';
                                %     test_signal_1a_P=test_signal_1a*P;
                                %     Xb=[test_signal_1a test_signal_1a_P];
                                %     W=subband_signal(sub_band).Wx2_TDCA;
                                %     TDCAR2(sub_band,jia)=corr2(W'*Xb,W'*Xa_train2(:,:,jia,sub_band));
                                % end


                            end
                        end

                        TRCAR00=sum((TRCAR0).*FB_coef,1);
                        [~,idx0]=max(TRCAR00);
                        if idx0==seq(test_fri)
                            n_correct(tw_length,1)=n_correct(tw_length,1)+1;
                        end
    
                        TRCAR11=sum((TRCAR1).*FB_coef,1);
                        [~,idx1]=max(TRCAR11);
                        if idx1==seq(test_fri)
                            n_correct(tw_length,2)=n_correct(tw_length,2)+1;
                        end

                        MTRCAR00=sum((MTRCAR0).*FB_coef,1);
                        [~,idx2]=max(MTRCAR00);
                        if idx2==seq(test_fri)
                            n_correct(tw_length,3)=n_correct(tw_length,3)+1;
                        end

                        MTRCAR11=sum((MTRCAR1).*FB_coef,1);
                        [~,idx3]=max(MTRCAR11);
                        if idx3==seq(test_fri)
                            n_correct(tw_length,4)=n_correct(tw_length,4)+1;
                        end

                        RTRCAR00=sum((RTRCAR0).*FB_coef,1);
                        [~,idx4]=max(RTRCAR00);
                        if idx4==seq(test_fri)
                            n_correct(tw_length,5)=n_correct(tw_length,5)+1;
                        end

                        RTRCAR11=sum((RTRCAR1).*FB_coef,1);
                        [~,idx5]=max(RTRCAR11);
                        if idx5==seq(test_fri)
                            n_correct(tw_length,6)=n_correct(tw_length,6)+1;
                        end

                        scTRCAR00=sum((scTRCAR0).*FB_coef,1);
                        [~,idx6]=max(scTRCAR00);
                        if idx6==seq(test_fri)
                            n_correct(tw_length,7)=n_correct(tw_length,7)+1;
                        end

                        scTRCAR11=sum((scTRCAR1).*FB_coef,1);
                        [~,idx7]=max(scTRCAR11);
                        if idx7==seq(test_fri)
                            n_correct(tw_length,8)=n_correct(tw_length,8)+1;
                        end

                        EPRCAR00=sum((EPRCA0).*FB_coef,1);
                        [~,idx2]=max(EPRCAR00);
                        if idx2==seq(test_fri)
                            n_correct(tw_length,9)=n_correct(tw_length,9)+1;
                        end

                        EPRCAR11=sum((EPRCA1).*FB_coef,1);
                        [~,idx2]=max(EPRCAR11);
                        if idx2==seq(test_fri)
                            n_correct(tw_length,10)=n_correct(tw_length,10)+1;
                        end

                        TDCAR00=sum((TDCAR0).*FB_coef,1);
                        [~,idx3]=max(TDCAR00);
                        if idx3==seq(test_fri)
                            n_correct(tw_length,11)=n_correct(tw_length,11)+1;
                        end

                        TDCAR11=sum((TDCAR1).*FB_coef,1);
                        [~,idx4]=max(TDCAR11);
                        if idx4==seq(test_fri)
                            n_correct(tw_length,12)=n_correct(tw_length,12)+1;
                        end
    

                    end
                end

             end
         end
    
        for i=1:length(TW)
            for j=1:20
                subj(sn).accuracy(i,j)=100*n_correct(i,j)/(d5-num_of_trials)/length(seq)/d5;
                subj(sn).ITR(i,j)=ITR(category,(subj(sn).accuracy(i,j)/100),60/(TW(i)+0.14));%清华数据集是1s的注释转移时间，欧洲数据集是0.5s注释转移时间
            end
        end
    end
    
    for i=1:length(TW)
                aa=0;aaa=0;
                bb=0;bbb=0;
                cc=0;ccc=0;
                dd=0;ddd=0;
                ee=0;eee=0;
                ff=0;fff=0;
                gg=0;ggg=0;
                hh=0;hhh=0;
                ii=0;iii=0;
                jj=0;jjj=0;
                kk=0;kkk=0;
                ll=0;lll=0;
    
                for sn=1:num_of_subj
                    aa=subj(sn).accuracy(i,1)+aa;aaa=subj(sn).ITR(i,1)+aaa;
                    bb=subj(sn).accuracy(i,2)+bb;bbb=subj(sn).ITR(i,2)+bbb;
                    cc=subj(sn).accuracy(i,3)+cc;ccc=subj(sn).ITR(i,3)+ccc;
                    dd=subj(sn).accuracy(i,4)+dd;ddd=subj(sn).ITR(i,4)+ddd;
                    ee=subj(sn).accuracy(i,5)+ee;eee=subj(sn).ITR(i,5)+eee;
                    ff=subj(sn).accuracy(i,6)+ff;fff=subj(sn).ITR(i,6)+fff;
                    gg=subj(sn).accuracy(i,7)+gg;ggg=subj(sn).ITR(i,7)+ggg;
                    hh=subj(sn).accuracy(i,8)+hh;hhh=subj(sn).ITR(i,8)+hhh;
                    ii=subj(sn).accuracy(i,9)+ii;iii=subj(sn).ITR(i,9)+iii;
                    jj=subj(sn).accuracy(i,10)+jj;jjj=subj(sn).ITR(i,10)+jjj;
                    kk=subj(sn).accuracy(i,11)+kk;kkk=subj(sn).ITR(i,11)+kkk;
                    ll=subj(sn).accuracy(i,12)+ll;lll=subj(sn).ITR(i,12)+lll;
    
    
                    algorithm(1).ACC_end(sn,i)=subj(sn).accuracy(i,1);%trca
                    algorithm(2).ACC_end(sn,i)=subj(sn).accuracy(i,2);%trca-lst
                    algorithm(3).ACC_end(sn,i)=subj(sn).accuracy(i,3);%mtrca
                    algorithm(4).ACC_end(sn,i)=subj(sn).accuracy(i,4);%mtrca-lst
                    algorithm(5).ACC_end(sn,i)=subj(sn).accuracy(i,5);%rtrca
                    algorithm(6).ACC_end(sn,i)=subj(sn).accuracy(i,6);%rtrca-lst
                    algorithm(7).ACC_end(sn,i)=subj(sn).accuracy(i,7);%sc-trca
                    algorithm(8).ACC_end(sn,i)=subj(sn).accuracy(i,8);%sc-trca-lst
                    algorithm(9).ACC_end(sn,i)=subj(sn).accuracy(i,9);%prca
                    algorithm(10).ACC_end(sn,i)=subj(sn).accuracy(i,10);%prca-lst
                    algorithm(11).ACC_end(sn,i)=subj(sn).accuracy(i,11);%tdca
                    algorithm(12).ACC_end(sn,i)=subj(sn).accuracy(i,12);%tdca-lst
    
                    algorithm(1).ITR_end(sn,i)=subj(sn).ITR(i,1);%trca
                    algorithm(2).ITR_end(sn,i)=subj(sn).ITR(i,2);%trca-lst
                    algorithm(3).ITR_end(sn,i)=subj(sn).ITR(i,3);%mtrca
                    algorithm(4).ITR_end(sn,i)=subj(sn).ITR(i,4);%mtrca-lst
                    algorithm(5).ITR_end(sn,i)=subj(sn).ITR(i,5);%rtrca
                    algorithm(6).ITR_end(sn,i)=subj(sn).ITR(i,6);%rtrca-lst
                    algorithm(7).ITR_end(sn,i)=subj(sn).ITR(i,7);%sc-trca
                    algorithm(8).ITR_end(sn,i)=subj(sn).ITR(i,8);%sc-trca-lst
                    algorithm(9).ITR_end(sn,i)=subj(sn).ITR(i,9);%prca
                    algorithm(10).ITR_end(sn,i)=subj(sn).ITR(i,10);%prca-lst
                    algorithm(11).ITR_end(sn,i)=subj(sn).ITR(i,11);%tdca
                    algorithm(12).ITR_end(sn,i)=subj(sn).ITR(i,12);%tdca-lst
    
                end
    
                average_subject_accuracy(i,1)=aa/num_of_subj;average_subject_ITR(i,1)=aaa/num_of_subj;
                average_subject_accuracy(i,2)=bb/num_of_subj;average_subject_ITR(i,2)=bbb/num_of_subj;
                average_subject_accuracy(i,3)=cc/num_of_subj;average_subject_ITR(i,3)=ccc/num_of_subj;
                average_subject_accuracy(i,4)=dd/num_of_subj;average_subject_ITR(i,4)=ddd/num_of_subj;
                average_subject_accuracy(i,5)=ee/num_of_subj;average_subject_ITR(i,5)=eee/num_of_subj;
                average_subject_accuracy(i,6)=ff/num_of_subj;average_subject_ITR(i,6)=fff/num_of_subj;
                average_subject_accuracy(i,7)=gg/num_of_subj;average_subject_ITR(i,7)=ggg/num_of_subj;
                average_subject_accuracy(i,8)=hh/num_of_subj;average_subject_ITR(i,8)=hhh/num_of_subj;
                average_subject_accuracy(i,9)=ii/num_of_subj;average_subject_ITR(i,9)=iii/num_of_subj;
                average_subject_accuracy(i,10)=jj/num_of_subj;average_subject_ITR(i,10)=jjj/num_of_subj;
                average_subject_accuracy(i,11)=kk/num_of_subj;average_subject_ITR(i,11)=kkk/num_of_subj;
                average_subject_accuracy(i,12)=ll/num_of_subj;average_subject_ITR(i,12)=lll/num_of_subj;
    
                sn1=[1:num_of_subj];
                data1=algorithm(1).ACC_end(sn1,i)';STD = std(data1);std_accuracy(i,1) = STD / sqrt(length(data1));
                data2=algorithm(2).ACC_end(sn1,i)';STD = std(data2);std_accuracy(i,2) = STD / sqrt(length(data2));
                data3=algorithm(3).ACC_end(sn1,i)';STD = std(data3);std_accuracy(i,3) = STD / sqrt(length(data3));
                data4=algorithm(4).ACC_end(sn1,i)';STD = std(data4);std_accuracy(i,4) = STD / sqrt(length(data4));
                data5=algorithm(5).ACC_end(sn1,i)';STD = std(data5);std_accuracy(i,5) = STD / sqrt(length(data5));
                data6=algorithm(6).ACC_end(sn1,i)';STD = std(data6);std_accuracy(i,6) = STD / sqrt(length(data6));
                data7=algorithm(7).ACC_end(sn1,i)';STD = std(data7);std_accuracy(i,7) = STD / sqrt(length(data7));
                data8=algorithm(8).ACC_end(sn1,i)';STD = std(data8);std_accuracy(i,8) = STD / sqrt(length(data8));
                data9=algorithm(9).ACC_end(sn1,i)';STD = std(data9);std_accuracy(i,9) = STD / sqrt(length(data9));
                data10=algorithm(10).ACC_end(sn1,i)';STD = std(data10);std_accuracy(i,10) = STD / sqrt(length(data10));
                data11=algorithm(11).ACC_end(sn1,i)';STD = std(data11);std_accuracy(i,11) = STD / sqrt(length(data11));
                data12=algorithm(12).ACC_end(sn1,i)';STD = std(data12);std_accuracy(i,12) = STD / sqrt(length(data12));
    
    
                data1=algorithm(1).ITR_end(sn1,i)';STD = std(data1);std_ITR(i,1) = STD / sqrt(length(data1));
                data2=algorithm(2).ITR_end(sn1,i)';STD = std(data2);std_ITR(i,2) = STD / sqrt(length(data2));
                data3=algorithm(3).ITR_end(sn1,i)';STD = std(data3);std_ITR(i,3) = STD / sqrt(length(data3));
                data4=algorithm(4).ITR_end(sn1,i)';STD = std(data4);std_ITR(i,4) = STD / sqrt(length(data4));
                data5=algorithm(5).ITR_end(sn1,i)';STD = std(data5);std_ITR(i,5) = STD / sqrt(length(data5));
                data6=algorithm(6).ITR_end(sn1,i)';STD = std(data6);std_ITR(i,6) = STD / sqrt(length(data6));
                data7=algorithm(7).ITR_end(sn1,i)';STD = std(data7);std_ITR(i,7) = STD / sqrt(length(data7));
                data8=algorithm(8).ITR_end(sn1,i)';STD = std(data8);std_ITR(i,8) = STD / sqrt(length(data8));
                data9=algorithm(9).ITR_end(sn1,i)';STD = std(data9);std_ITR(i,9) = STD / sqrt(length(data9));
                data10=algorithm(10).ITR_end(sn1,i)';STD = std(data10);std_ITR(i,10) = STD / sqrt(length(data10));
                data11=algorithm(11).ITR_end(sn1,i)';STD = std(data11);std_ITR(i,11) = STD / sqrt(length(data11));
                data12=algorithm(12).ITR_end(sn1,i)';STD = std(data12);std_ITR(i,12) = STD / sqrt(length(data12));
    
    end
end                 
    % t = 0:1/Fs:1/Fs * (1250-1);
                            % f = linspace(0, Fs, length(t));
                            % figure;                
                            % PSD1 = (subband_signal(sub_band).SSVEPdata2(:,:,j,i))';
                            % PSD1 = fft(PSD1);
                            % N = length(PSD1);
                            % plot(f, abs(PSD1));
                            % title('Amplitude Spectrum');
                            % xlabel('Frequency (Hz)');
                            % ylabel('Amplitude');
                            % xlim([10 50]);
                            % ylim([0 50]);
function ref_target = generation_sin_cos_template(sti_f_target,sig_len,Fs,pha_val_target,num_of_harmonics)
        testFres = sti_f_target * (1:num_of_harmonics)';
        t = 0:1/Fs:1/Fs * (sig_len-1);
        ref_target = [cos( 2 * pi * testFres * t +pha_val_target* (1:num_of_harmonics)');...
        sin( 2 * pi * testFres * t+pha_val_target* (1:num_of_harmonics)')];
end               