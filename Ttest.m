num_of_subj=12;
sn1=[1:num_of_subj];
for tim=1:9
    data1=algorithm(1).ACC_end(sn1,tim)';
    data2=algorithm(2).ACC_end(sn1,tim)';

    % 使用 MATLAB 的 ttest 函数计算配对 t 检验
    [h, p, ci, stats] = ttest(data1, data2);

    % 输出结果
    fprintf('t 值: %f\n', stats.tstat);
    fprintf('自由度: %d\n', stats.df);
    fprintf('p 值: %f\n', p);


    if h == 1
        fprintf('拒绝零假设，两个算法的准确率有显著差异\n');
            if p <=0.001
                dif(tim,:)=3;
            elseif p <=0.01
                dif(tim,:)=2;
            elseif p <=0.05
                dif(tim,:)=1;
            end
    else
        fprintf('无法拒绝零假设，两个算法的准确率没有显著差异\n');
        dif(tim,:)=0;
    end
end
dif