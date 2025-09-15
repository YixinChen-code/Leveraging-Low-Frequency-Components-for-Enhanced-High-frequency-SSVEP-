clear;
clc;
dataset=1;
if dataset==1
    num_of_subj = 12;%被试个数
    Fs = 500;%这里的采样率是下采样之后的250HZ
    latencyDelay = 0.14*Fs;
    num_of_trials=2; 
    Na=4;                               %随机取的低频信号的个数
    Nb=8;
    num_of_harmonics=2;                 % for all cca-based methods，应该是谐波数量
    num_of_subbands= 1;                  % for all cca-based methods，应该是子带数量
    
    num_of_wn=4;                        % for TDCA 
    num_of_k=9;                         % for TDCA 子空间个数
    num_of_delay=4;                     % for TDCA
    
    min_length=0.3;
    delta_t=0.1;
    max_length=1.5;                     % [min_length:delta_t:max_length]
    TW=min_length:delta_t:max_length;  %划分短时间窗口长度：1s--5s
    average_subject_accuracy = zeros(length(TW),9);
    average_subject_ITR = zeros(length(TW),9);

    %%%%%%%%%%%%%%%% time-window length (min_length:delta_t:max_length)
    % 8  10 12 14 16 18 20 22 24 26 28 30 32 34 36 38 40 42 44 46 54 56 58 60
    % 1  2  3  4  5  6  7  8  9  10 11 12 13 14 15 16 17 18 19 20 21 22 23 24
   
    Freq1 = [   3   5  7   11];%中低频数字
    Freq11 = [ 12  16  20  28];%中低频对应频率       
    Freq2 = [   9  13  17  22];%高频数字
    Freq22 = [ 24  32  40  56];%高频对应频率
      
    frequency=[Freq1;Freq2];
    category=length(Freq2);%ITR分类数量
    ch_used=[13 14 15 16 17 18 19 20]; % POZ通道为56index
    
    seed = RandStream('mt19937ar','Seed','shuffle');
    fb_coefs = [1:num_of_subbands].^(-1.25)+0.25;
    FB_coef=fb_coefs'*ones(1,length(Freq2));
    
    for sn=7  %被试遍历
        fprintf('SN= %f \n',sn);
        Fs=500;
        %% 获取第sn个被试处理好的数据,从处理好储存的位置中直接提取
        str =  'F:\Article_Reproduction\SSVEP\myself_transfer\data\Low_high_fre_SSVEp_stimuli_database\';
        str = strcat(str,'S',num2str(sn),'.mat\');
        subject_data = load(str);
        data = subject_data.eeg;
        eeg1=data(ch_used,0.5*Fs+latencyDelay+1:floor(latencyDelay)+3.5*Fs,frequency(1,:),:);%取低频数据
        eeg2=data(ch_used,0.5*Fs+latencyDelay+1:floor(latencyDelay)+3.5*Fs,frequency(2,:),:);%取高频数据
        [d2,d3,d4,d5]=size(eeg1);%d1深度，d2通道数，d3采样点，d4频率数，d5,trials数  
    
         for i=1:1:d4           %刺激
             for sub_band=1:num_of_subbands
                %% 切比雪夫滤波器参数
                % Chebyshev Type I filter design（8-90HZ带通滤波）
                Wp1 = [(sub_band*Freq22(i))/(Fs/2) 90/(Fs/2)];  %指定了带通滤波器的通带边界频率范围，单位为 Hz。Fs/2 表示 Nyquist 频率，即采样频率的一半。
                Ws1 = [(sub_band*Freq22(i)-2)/(Fs/2) 100/(Fs/2)];   %指定了带通滤波器的阻带边界频率范围，单位为 Hz。这里的 (8*k-2) 和 100 是经验性的选择，可以根据具体需求进行调整。
                % Wp1 = [(sub_band*28)/(Fs/2) 90/(Fs/2)];  %指定了带通滤波器的通带边界频率范围，单位为 Hz。Fs/2 表示 Nyquist 频率，即采样频率的一半。
                % Ws1 = [(sub_band*28-2)/(Fs/2) 100/(Fs/2)];   %指定了带通滤波器的阻带边界频率范围，单位为 Hz。这里的 (8*k-2) 和 100 是经验性的选择，可以根据具体需求进行调整。
                % 这里测试了用陈老师的FB设计方法不如直接用倍频设计
    
                [N,Wn] = cheb1ord(Wp1,Ws1,3,10);  %使用切比雪夫 Type I 方法设计滤波器的阶数 N 和归一化截止频率 Wn。参数 3 表示滤波器的通带波纹为 3 dB，参数 40 表示阻带衰减为 40 dB。
                [bpB1,bpA1] = cheby1(N,0.5,Wn);
        
                for j=1:1:d5        %trials 
                    y1=reshape(eeg1(:,:,i,j),d2,d3);
                    y2=reshape(eeg2(:,:,i,j),d2,d3);           
                    for ch_no=1:d2  %通道
                        tmp1=filtfilt(bpB1,bpA1,y1(ch_no,:));
                        tmp2=filtfilt(bpB1,bpA1,y2(ch_no,:));
    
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
         n_correct=zeros(length(TW),9); % Count how many correct detection 9代表9种方法，但是这里我们只用了CCA所以是为了储存其他方法
         TW=min_length:delta_t:max_length; %划分短时间窗口长度：0.2s-2s
         TW_p=round(TW*Fs);% 转化为样本点数
         
         for tw_length=8
             clear Xa Xa_train0 Xa_train1
             fprintf('Testing TW %fs \n',TW(tw_length));
             sig_len=TW_p(tw_length);% 时间窗的长度就是当前数据的长度
             
             seq_0=zeros(d5,num_of_trials);
             for run=1 %这里要好好理解，这里是要将所有情况都考虑到，所以称为轮数。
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

                %%%%%%%%%%%    My_self_TDCA_TRCA       
                %有个问题，要不要取当前数据长度？还是等最后
                for sub_band=1:num_of_subbands 
                    n_ch=d2;
                    Wz=[];
                    for jj=1:length(Freq22)
                        SSVEPdata3(:,1:1:sig_len+num_of_delay-1,:,jj)=mean(subband_signal(sub_band).SSVEPdata2(:,1:sig_len+num_of_delay-1,idx_traindata,jj),3);
                        X_tem=reshape(SSVEPdata3(:,1:sig_len+num_of_delay-1,:,jj),d2,[]);
                        Ref=ref_signal_nh(Freq22(jj),Fs,0,sig_len,num_of_harmonics);
                        [Q_ref1,R_ref1]=qr(Ref',0);
                        P=Q_ref1*Q_ref1';
                        for num_na=1:Na
                            % X_M=reshape(mean(subband_signal(sub_band).SSVEPdata1(:,1:sig_len+num_of_delay-1,num_na:d5,jj),3),d2,[]);%取jj刺激的第num_na个低频数据
                            X_M=reshape(mean(subband_signal(sub_band).SSVEPdata1(:,1:sig_len+num_of_delay-1,idx_slectdata(num_na:Nb),jj),3),d2,[]);%取jj刺激的第num_na个低频数据
                            w0_old=randn(n_ch,n_ch);%n_ch是通道数，这里随机生成W
                            e_old=norm(X_tem - w0_old * X_M);%根据当前的W最小二乘的差
                            w0_new = X_tem * X_M' * inv(X_M * X_M');%近似解
                            e_new=norm(X_tem - w0_new * X_M);%根据当前的W最小二乘的差
                            SSVEPdata5(:,1:sig_len+num_of_delay-1,num_na,jj)=w0_new * X_M;%9*50  1:sig_len+num_of_delay-1
                        end
                        %这里已经生成了对齐后的4个新数据了，下一步就是利用新数据去训练W空间滤波器
                        subband_signal(sub_band).SSVEPdata6(:,1:sig_len+num_of_delay-1,:,jj) = cat(3, subband_signal(sub_band).SSVEPdata2(:,1:sig_len+num_of_delay-1,idx_traindata,jj), SSVEPdata5(:,1:sig_len+num_of_delay-1,:,jj));
                        trca_X2=[];
                        trca_X1=zeros(d2,sig_len);%通道数*数据长度
    
                        for tr=1:(num_of_trials+Na)
                            X0=reshape(subband_signal(sub_band).SSVEPdata6(:,1:sig_len,tr,jj),d2,sig_len);
                            X0=X0-mean(X0,2)*ones(1,length(X0));
                            X0=X0./(std(X0')'*ones(1,length(X0)));
                            trca_X1=trca_X1+X0;
                            trca_X2=[trca_X2;X0'];
    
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
                        S=trca_X1*trca_X1'-trca_X2'*trca_X2;
                        Q=trca_X2'*trca_X2;
                        [eig_v1,eig_d1]=eig(Q\S);
                        [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                        eig_vec=eig_v1(:,sort_idx);
                        Wz=[Wz eig_vec(:,1)];
    
                        Xa_train1(:,:,jj,sub_band)=mean(Xa(:,:,:,jj),3);
                    end
                    subband_signal(sub_band).Wx1_eTRCA=Wz;%增加基频信号后的TRCA空间滤波器
    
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

                %%%%%%%%%%%    My_self_TDCA_TRCA       
                for sub_band=1:num_of_subbands 
                    n_ch=d2;
                    Wz=[];
                    for jj=1:length(Freq2)
                        SSVEPdata3(:,1:1:sig_len+num_of_delay-1,:,jj)=mean(subband_signal(sub_band).SSVEPdata2(:,1:sig_len+num_of_delay-1,idx_traindata,jj),3);
                        X_tem=reshape(SSVEPdata3(:,1:sig_len+num_of_delay-1,:,jj),d2,[]);
                        for num_na=1:Na
                            % SSVEPdata4(:,1:sig_len+num_of_delay-1,num_na,jj)=mean(subband_signal(sub_band).SSVEPdata1(:,1:sig_len+num_of_delay-1,num_na:d5,jj),3);
                            % X_M=reshape(SSVEPdata4(:,1:sig_len+num_of_delay-1,num_na,jj),d2,[]);%取jj刺激的第num_na个低频数据
                            X_M=reshape(mean(subband_signal(sub_band).SSVEPdata1(:,1:sig_len+num_of_delay-1,idx_slectdata(num_na:Nb),jj),3),d2,[]);%取jj刺激的第num_na个低频数据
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

                for i=length(Freq2) %刺激
                    for sub_band=1:num_of_subbands
                        subband_signal(sub_band).templates_target1(i,:,1:sig_len)=mean(subband_signal(sub_band).SSVEPdata6(:,1:sig_len,:,i),3); %添加基频信息模版
                        subband_signal(sub_band).templates_target0(i,:,1:sig_len)=mean(subband_signal(sub_band).SSVEPdata2(:,1:sig_len,idx_traindata(1:num_of_trials),i),3);  %原始信号模版
                    
                        figure1=reshape(subband_signal(sub_band).templates_target0(i,:,1:sig_len),d2,[]);
                        figure2=reshape(subband_signal(sub_band).templates_target1(i,:,1:sig_len),d2,[]);

                        figure1=figure1-mean(figure1,2)*ones(1,length(figure1));
                        figure1=figure1./(std(figure1')'*ones(1,length(figure1)));

                        figure2=figure2-mean(figure2,2)*ones(1,length(figure2));
                        figure2=figure2./(std(figure2')'*ones(1,length(figure2)));

                        % 计算Pearson相关系数
                        Time_domain(i).origin_signal=subband_signal(sub_band).Wx1_eTRCA(:,1)'*figure1;
                        Time_domain(i).artificial_signal=subband_signal(sub_band).Wx1_eTRCA(:,1)'*figure2;
                        Time_domain(i).correlation_coefficient = corr(Time_domain(i).origin_signal', Time_domain(i).artificial_signal', 'type', 'Pearson');
                        
                        % 计算均方误差（MSE）
                        Time_domain(i).mse_value = immse(Time_domain(i).origin_signal, Time_domain(i).artificial_signal);
                        
                        % 显示计算结果
                        disp(['Time_domain Pearson相关系数: ', num2str(Time_domain(i).correlation_coefficient)]);
                        disp(['Time_domain 均方误差（MSE）: ', num2str(Time_domain(i).mse_value)]);

                        [Frequency_domain(i).origin_signal,Frequency_domain(i).f1]=fft_5F(subband_signal(sub_band).Wx1_eTRCA(:,1)'*figure1,500,0.5);
                        [Frequency_domain(i).artificial_signal,Frequency_domain(i).f2]=fft_5F(subband_signal(sub_band).Wx1_eTRCA(:,1)'*figure2,500,0.5);


                        Frequency_domain(i). correlation_coefficient = corr(Frequency_domain(i).origin_signal(1,[20:2:88]*0.5+1)', Frequency_domain(i).artificial_signal(1,[20:2:88]*0.5+1)', 'type', 'Pearson');
                        
                        % 计算均方误差（MSE）
                        Frequency_domain(i).mse_value = immse(Frequency_domain(i).origin_signal(1,[20:2:88]*0.5+1), Frequency_domain(i).artificial_signal(1,[20:2:88]*0.5+1));
                        
                        % 显示计算结果
                        disp(['Frequency_domain Pearson相关系数: ', num2str(Frequency_domain(i).correlation_coefficient)]);
                        disp(['Frequency_domain 均方误差（MSE）: ', num2str(Frequency_domain(i).mse_value)]);


                        figure;                
                        plot(Frequency_domain(i).f1(1,[20:2:88]*0.5+1), Frequency_domain(i).origin_signal(1,[20:2:88]*0.5+1),"k");
                        title('Amplitude Spectrum');
                        xlabel('Frequency (Hz)');
                        ylabel('Amplitude');
                        xlim([20 88]);
                        ylim([0 0.4]);
                        hold on
                        plot(Frequency_domain(i).f2(1,[20:2:88]*0.5+1), Frequency_domain(i).artificial_signal(1,[20:2:88]*0.5+1),"r");
                        title('Amplitude Spectrum');
                        xlabel('Frequency (Hz)');
                        ylabel('Amplitude');
                        xlim([20 88]);
                        ylim([0 0.4]);
                        % 
                        tim=[1:size(Time_domain(i).origin_signal,2)]/Fs;
                        figure;                
                        plot(tim,Time_domain(i).origin_signal,"k");
                        title('Amplitude Spectrum');
                        xlabel('Time (s)');
                        ylabel('Amplitude');
                        % xlim([20 80]);
                        ylim([-3 3]);
                        hold on
                        plot(tim,Time_domain(i).artificial_signal,"r");
                        title('Amplitude Spectrum');
                        xlabel('Time (s)');
                        ylabel('Amplitude');
                        % xlim([20 100]);
                        ylim([-3 3]);
                        
                    end
                end
                
                    
             end
         end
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
    Fs = 250;%这里的采样率是下采样之后的250HZ
    latencyDelay = 0.14*Fs;
    num_of_trials=2; 
    Na=4;                               %随机取的低频信号的个数
    Nb=8;
    num_of_harmonics=2;                 % for all cca-based methods，应该是谐波数量
    num_of_subbands= 1;                  % for all cca-based methods，应该是子带数量
    
    num_of_wn=4;                        % for TDCA
    num_of_k=9;                         % for TDCA 子空间个数
    num_of_delay=10;                     % for TDCA
    
    min_length=0.3;
    delta_t=0.1;
    max_length=1.5;                     % [min_length:delta_t:max_length]
    TW=min_length:delta_t:max_length; %划分短时间窗口长度：1s--5s
    average_subject_accuracy = zeros(length(TW),9);
    average_subject_ITR = zeros(length(TW),9);

    %%%%%%%%%%%%%%%% time-window length (min_length:delta_t:max_length)
    % Freq1 = [15 16 17 18 19 20 21 22 23 24 26 27 28 29];%中低频
    % Freq2 = [30 32 34 36 38 40 42 44 46 48 52 54 56 58];%高频
    
    % Freq1 = [15 16 17 18 19 20 ];%中低频
    % Freq2 = [30 32 34 36 38 40  ];%高频
    
    Freq1 = [  12  16  20  28 ];%中低频
    Freq2 = [  24  32  40  56  ];%高频
    
    
    % Freq1 = [21 22 23 24 26 27 28 29];%中低频
    % Freq2 = [42 44 46 48 52 54 56 58];%高频
    frequency=[Freq1;Freq2];
    category=length(Freq2);%ITR分类数量
    ch_used=[48 54 55 56 57 58 61 62 63]; % POZ通道为56index
    %%%%%%%%%
    %思路如下：首先在训练阶段，得到低频子频信号，然后在线实验中针对得到的高频信号，
    % 分别加入训练的基频信号，将其中相关性最高的定义为与倍频相关的信号作为识别
    
    seed = RandStream('mt19937ar','Seed','shuffle');
    fb_coefs = [1:num_of_subbands].^(-1.25)+0.25;
    FB_coef=fb_coefs'*ones(1,length(Freq2));
    
    for sn=7  %被试遍历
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
         n_correct=zeros(length(TW),9); % Count how many correct detection 9代表9种方法，但是这里我们只用了CCA所以是为了储存其他方法
         TW=min_length:delta_t:max_length; %划分短时间窗口长度：0.2s-2s
         TW_p=round(TW*Fs);% 转化为样本点数
         
         for tw_length=8
             clear Xa Xa_train0 Xa_train1
             fprintf('Testing TW %fs \n',TW(tw_length));
             sig_len=TW_p(tw_length);% 时间窗的长度就是当前数据的长度
             
             seq_0=zeros(d5,num_of_trials);
             for run=1 %这里要好好理解，这里是要将所有情况都考虑到，所以称为轮数。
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

                %%%%%%%%%%%    My_self_TDCA_TRCA       
                %有个问题，要不要取当前数据长度？还是等最后
                for sub_band=1:num_of_subbands 
                    n_ch=d2;
                    Wz=[];
                    for jj=1:length(Freq2)
                        SSVEPdata3(:,1:1:sig_len+num_of_delay-1,:,jj)=mean(subband_signal(sub_band).SSVEPdata2(:,1:sig_len+num_of_delay-1,idx_traindata,jj),3);
                        X_tem=reshape(SSVEPdata3(:,1:sig_len+num_of_delay-1,:,jj),d2,[]);
                        Ref=ref_signal_nh(Freq2(jj),Fs,0,sig_len,num_of_harmonics);
                        [Q_ref1,R_ref1]=qr(Ref',0);
                        P=Q_ref1*Q_ref1';
                        for num_na=1:Na
                            % X_M=reshape(mean(subband_signal(sub_band).SSVEPdata1(:,1:sig_len+num_of_delay-1,num_na:d5,jj),3),d2,[]);%取jj刺激的第num_na个低频数据
                            X_M=reshape(mean(subband_signal(sub_band).SSVEPdata1(:,1:sig_len+num_of_delay-1,idx_slectdata(num_na:Nb),jj),3),d2,[]);%取jj刺激的第num_na个低频数据
                            w0_old=randn(n_ch,n_ch);%n_ch是通道数，这里随机生成W
                            e_old=norm(X_tem - w0_old * X_M);%根据当前的W最小二乘的差
                            w0_new = X_tem * X_M' * inv(X_M * X_M');%近似解
                            e_new=norm(X_tem - w0_new * X_M);%根据当前的W最小二乘的差
                            SSVEPdata5(:,1:sig_len+num_of_delay-1,num_na,jj)=w0_new * X_M;%9*50  1:sig_len+num_of_delay-1
                        end
                        %这里已经生成了对齐后的4个新数据了，下一步就是利用新数据去训练W空间滤波器
                        subband_signal(sub_band).SSVEPdata6(:,1:sig_len+num_of_delay-1,:,jj) = cat(3, subband_signal(sub_band).SSVEPdata2(:,1:sig_len+num_of_delay-1,idx_traindata,jj), SSVEPdata5(:,1:sig_len+num_of_delay-1,:,jj));
                        trca_X2=[];
                        trca_X1=zeros(d2,sig_len);%通道数*数据长度
    
                        for tr=1:(num_of_trials+Na)
                            X0=reshape(subband_signal(sub_band).SSVEPdata6(:,1:sig_len,tr,jj),d2,sig_len);
                            X0=X0-mean(X0,2)*ones(1,length(X0));
                            X0=X0./(std(X0')'*ones(1,length(X0)));
                            trca_X1=trca_X1+X0;
                            trca_X2=[trca_X2;X0'];
    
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
                        S=trca_X1*trca_X1'-trca_X2'*trca_X2;
                        Q=trca_X2'*trca_X2;
                        [eig_v1,eig_d1]=eig(Q\S);
                        [eig_val,sort_idx]=sort(diag(eig_d1),'descend');
                        eig_vec=eig_v1(:,sort_idx);
                        Wz=[Wz eig_vec(:,1)];
    
                        Xa_train1(:,:,jj,sub_band)=mean(Xa(:,:,:,jj),3);
                    end
                    subband_signal(sub_band).Wx1_eTRCA=Wz;%增加基频信号后的TRCA空间滤波器
    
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

                 %%%%%%%%%%%    My_self_TDCA_TRCA       
                for sub_band=1:num_of_subbands 
                    n_ch=d2;
                    Wz=[];
                    for jj=1:length(Freq2)
                        SSVEPdata3(:,1:1:sig_len+num_of_delay-1,:,jj)=mean(subband_signal(sub_band).SSVEPdata2(:,1:sig_len+num_of_delay-1,idx_traindata,jj),3);
                        X_tem=reshape(SSVEPdata3(:,1:sig_len+num_of_delay-1,:,jj),d2,[]);

                        X_tem=X_tem-mean(X_tem,2)*ones(1,length(X_tem));
                        X_tem=X_tem./(std(X_tem')'*ones(1,length(X_tem)));
                        for num_na=1:Na
                            % SSVEPdata4(:,1:sig_len+num_of_delay-1,num_na,jj)=mean(subband_signal(sub_band).SSVEPdata1(:,1:sig_len+num_of_delay-1,num_na:d5,jj),3);
                            % X_M=reshape(SSVEPdata4(:,1:sig_len+num_of_delay-1,num_na,jj),d2,[]);%取jj刺激的第num_na个低频数据
                            X_M=reshape(mean(subband_signal(sub_band).SSVEPdata1(:,1:sig_len+num_of_delay-1,idx_slectdata(num_na:Nb),jj),3),d2,[]);%取jj刺激的第num_na个低频数据
                            
                            X_M=X_M-mean(X_M,2)*ones(1,length(X_M));
                            X_M=X_M./(std(X_M')'*ones(1,length(X_M)));
                            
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
                
                for i=1:length(Freq2) %刺激
                    for sub_band=1:num_of_subbands
                        subband_signal(sub_band).templates_target1(i,:,1:sig_len)=mean(subband_signal(sub_band).SSVEPdata6(:,1:sig_len,:,i),3); %添加基频信息模版
                        subband_signal(sub_band).templates_target0(i,:,1:sig_len)=mean(subband_signal(sub_band).SSVEPdata2(:,1:sig_len,idx_traindata(1:num_of_trials),i),3);  %原始信号模版
                    
                        figure1=reshape(subband_signal(sub_band).templates_target0(i,:,1:sig_len),d2,[]);
                        figure2=reshape(subband_signal(sub_band).templates_target1(i,:,1:sig_len),d2,[]);

                        figure1=figure1-mean(figure1,2)*ones(1,length(figure1));
                        figure1=figure1./(std(figure1')'*ones(1,length(figure1)));

                        figure2=figure2-mean(figure2,2)*ones(1,length(figure2));
                        figure2=figure2./(std(figure2')'*ones(1,length(figure2)));

                        % 计算Pearson相关系数
                        Time_domain(i).origin_signal=subband_signal(sub_band).Wx1_eTRCA(:,1)'*figure1;
                        Time_domain(i).artificial_signal=subband_signal(sub_band).Wx1_eTRCA(:,1)'*figure2;
                        Time_domain(i).correlation_coefficient = corr(Time_domain(i).origin_signal', Time_domain(i).artificial_signal', 'type', 'Pearson');
                        
                        % 计算均方误差（MSE）
                        Time_domain(i).mse_value = immse(Time_domain(i).origin_signal, Time_domain(i).artificial_signal);
                        
                        % 显示计算结果
                        disp(['Time_domain Pearson相关系数: ', num2str(Time_domain(i).correlation_coefficient)]);
                        disp(['Time_domain 均方误差（MSE）: ', num2str(Time_domain(i).mse_value)]);

                        [Frequency_domain(i).origin_signal,Frequency_domain(i).f1]=fft_5F(subband_signal(sub_band).Wx1_eTRCA(:,1)'*figure1,250,1);
                        [Frequency_domain(i).artificial_signal,Frequency_domain(i).f2]=fft_5F(subband_signal(sub_band).Wx1_eTRCA(:,1)'*figure2,250,1);


                        Frequency_domain(i). correlation_coefficient = corr(Frequency_domain(i).origin_signal(1,[20:1:88])', Frequency_domain(i).artificial_signal(1,[20:1:88])', 'type', 'Pearson');
                        
                        % 计算均方误差（MSE）
                        Frequency_domain(i).mse_value = immse(Frequency_domain(i).origin_signal(1,[20:1:88]), Frequency_domain(i).artificial_signal(1,[20:1:88]));
                        
                        % 显示计算结果
                        disp(['Frequency_domain Pearson相关系数: ', num2str(Frequency_domain(i).correlation_coefficient)]);
                        disp(['Frequency_domain 均方误差（MSE）: ', num2str(Frequency_domain(i).mse_value)]);


                        figure;                
                        plot(Frequency_domain(i).f1(1,[20:1:88]), Frequency_domain(i).origin_signal(1,[20:1:88]),"k");
                        title('Amplitude Spectrum');
                        xlabel('Frequency (Hz)');
                        ylabel('Amplitude');
                        % xlim([20 88]);
                        ylim([0 0.4]);
                        hold on
                        plot(Frequency_domain(i).f2(1,[20:1:88]), Frequency_domain(i).artificial_signal(1,[20:1:88]),"r");
                        title('Amplitude Spectrum');
                        xlabel('Frequency (Hz)');
                        ylabel('Amplitude');
                        % xlim([20 88]);
                        ylim([0 0.4]);
                        % 
                        tim=[1:size(Time_domain(i).origin_signal,2)]/Fs;
                        figure;                
                        plot(tim,Time_domain(i).origin_signal,"k");
                        title('Amplitude Spectrum');
                        xlabel('Time (s)');
                        ylabel('Amplitude');
                        % xlim([20 80]);
                        ylim([-3 3]);
                        hold on
                        plot(tim,Time_domain(i).artificial_signal,"r");
                        title('Amplitude Spectrum');
                        xlabel('Time (s)');
                        ylabel('Amplitude');
                        % xlim([20 100]);
                        ylim([-3 3]);
                        
                    end
                end
    


             end
         end
    end
end                 

                   