%% A8.1 | Filter specification analysis (833 Hz HP only)
% Run from anywhere inside the repository. No additional toolbox required.
% Uses continuous calibrated design recordings.
% Calibration and gravity compensation are causal and precede spectral analysis.
% Candidate responses are illustrative Butterworth designs, NOT final FIR/IIR.
clearvars; close all; clc;

%% Settings
projectRoot=fileparts(fileparts(fileparts(mfilename('fullpath'))));
dataDir=fullfile(projectRoot,'Data');
outputDir=fullfile(projectRoot,'PCFiles','matlab','filter_specifications','continuous');
classes=["idle","square","triangle","circle","stroke"];
referenceHz=783.64527928; rateTolerance=0.05;
% Only repetitions 1 and 2 of the continuous gesture blocks enter design.
calibrationSession=fullfile(dataDir,'calibration','session_20261207_133712_850869');
designRepetitions=[1 2];
% Measured sensor constants, from the 18-pose norm fit and three table captures.
% Raw counts -> subtract bias -> multiply by scale/sensitivity -> physical units.
cal.accelBiasCounts=[247.739968499555 -333.978040923928 22.684732356725];
cal.accelScale=[0.996861083255453 0.994021695218374 0.997366236802380];
cal.gyroBias_dps=[0.74779467 -0.00649019 -0.21806658];
cal.window_s=0.25; cal.dwell_s=0.30;
cal.gyroRMS_dps=8; cal.accelVariation_g=0.05; cal.accelNormTolerance_g=0.04;
cal.gravityTau_s=0.20; cal.gravityMotionTau_s=0.35; cal.gyroBiasTau_s=30;
cal.biasGyroRMS_dps=0.4; cal.biasAccelVariation_g=0.008;
cal.biasAccelNormTolerance_g=0.015; cal.biasDwell_s=0.7;
cal.continuousInit_s=1.0;
accel_mg_per_LSB=0.122; gyro_dps_per_LSB=0.00875; g0=9.80665;
cal.accelGPerCount=accel_mg_per_LSB/1000; cal.gyroDpsPerCount=gyro_dps_per_LSB;
sensorNames=["Accelerometer","Gyroscope"];
units=["(m/s^2)^2/Hz","(deg/s)^2/Hz"];
welchWindow_s=1.5; overlapFraction=0.5;
% Editable candidates: [passband edge Hz, stopband edge Hz, Apass dB, Astop dB]
specNames=["Aggressive","Balanced","Conservative"];
specs=[3 8 1 30; 5 10 1 30; 10 20 1 30];
selectedSpec=2; % starting proposal only, not a finalized choice
colors=lines(numel(classes)); specColors=lines(size(specs,1));

%% Load and validate design recordings; compensate before windowing
if ~isfolder(outputDir), mkdir(outputDir); end
Pstationary=[];
[R,Audit,stationary]=loadContinuousLocal(calibrationSession,classes,designRepetitions,cal,g0,referenceHz,rateTolerance);
assert(~isempty(R),'No valid continuous design recordings found.');
M = numel(R); group = [R.classIndex]'; fsPC = [R.fsPC]'; Fs = median(fsPC);
for c=1:numel(classes)
    if ~any(group==c), error('No accepted recordings for %s.',classes(c)); end
end
fprintf('\nAccepted %d / %d source recordings; %d design windows. Common Fs = %.3f Hz (median PC reception).\n',nnz(Audit.Status=="Accepted"),height(Audit),M,Fs);
fprintf('Gravity compensation precedes PSD.\n');
fprintf('Continuous captures use accepted CRC/sequence-verified metadata and full pre-roll.\n');
fprintf('Repetitions outside [%s] are excluded from gesture specification design.\n',num2str(designRepetitions));
if any(~[R.startRest]), warning('Some continuous source blocks failed the startup rest heuristic; inspect recording_audit.csv.'); end
if any([R.clip]>0), warning('One or more recordings contain ADC rail values; inspect clipping before filter design.'); end
writetable(Audit,fullfile(outputDir,'recording_audit.csv'));
fid=fopen(fullfile(outputDir,'calibration_used.json'),'w');
assert(fid>=0,'Cannot save calibration settings.');
fprintf(fid,'%s\n',jsonencode(cal,'PrettyPrint',true)); fclose(fid);

%% Compute spectra and cumulative power (all individual trials)
% Uniform sample order at median measured reception rate; PC times are batched.
% Mean-center for AC power analysis only. Do not remove DC from actual inputs.
% The unfiltered reference here is already calibrated and gravity-compensated.
L=2*floor(min(round(welchWindow_s*Fs),min([R.n]))/2);
f=(0:L/2)'*Fs/L; df=Fs/L;
Psensor=zeros(numel(f),2,M); Csensor=Psensor;
for k=1:M
    X=R(k).X; P=welchLocal(X-mean(X,1),Fs,L,overlapFraction);
    Psensor(:,:,k)=[sum(P(:,1:3),2),sum(P(:,4:6),2)];
    Csensor(:,:,k)=cumulativeLocal(Psensor(:,:,k));
end
assert(all(isfinite(Csensor),'all'),'A recording has zero AC power or invalid spectrum.');
classP=zeros(numel(f),2,numel(classes)); classC=classP;
for c=1:numel(classes)
    classP(:,:,c)=median(Psensor(:,:,group==c),3);
    classC(:,:,c)=median(Csensor(:,:,group==c),3);
end

%% Long table-stationary reference, with identical compensation
% Use all three accepted 60-second calibration recordings, not a single
% earlier idle_hand file. Their median PSD estimates stationary sensor noise.
if ~isempty(stationary)
    Q=zeros(numel(f),6,numel(stationary));
    for k=1:numel(stationary)
        X=stationary{k}; Q(:,:,k)=welchLocal(X-mean(X,1),Fs,L,overlapFraction);
    end
    Pstationary=median(Q,3);
else
    fprintf('No verified long stationary calibration reference; using idle class only.\n');
end

%% Figure 1 | Where is the useful movement and idle power?
figure('Name','Gesture spectra','Color','w','Position',[80 80 1250 520]);
tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
for s=1:2
    nexttile; hold on;
    for c=1:numel(classes)
        semilogy(f,max(classP(:,s,c),realmin),'Color',colors(c,:),'LineWidth',1.7,'DisplayName',classes(c));
    end
    if ~isempty(Pstationary)
        cols=(s-1)*3+(1:3);
        semilogy(f,max(sum(Pstationary(:,cols),2),realmin),'k--','LineWidth',1.4,'DisplayName','Stationary reference');
    end
    set(gca,'YScale','log'); grid on; box on; xlim([0 40]);
    xlabel('Frequency (Hz)'); ylabel(units(s)); title(sensorNames(s));
    legend('Location','best');
end
sgtitle("Median compensated gesture PSD | continuous | summed axis power");

%% Figure 2 | Retained power versus ideal bandwidth
figure('Name','Gesture bandwidth','Color','w','Position',[80 80 1250 520]);
tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
for s=1:2
    nexttile; hold on;
    for c=1:numel(classes)
        plot(f,100*classC(:,s,c),'Color',colors(c,:),'LineWidth',1.8,'DisplayName',classes(c));
    end
    % Dotted envelope: minimum over every accepted active design trial.
    plot(f,100*min(Csensor(:,s,group~=1),[],3),'k:','LineWidth',1.7,'DisplayName','Worst active trial');
    for hz=[5 10 15 20], xline(hz,':','HandleVisibility','off'); end
    yline(95,'--','95%','HandleVisibility','off');
    xlabel('Upper frequency (Hz)'); ylabel('Retained AC power (%)');
    xlim([0 30]); ylim([0 102]); grid on; box on; title(sensorNames(s)); legend('Location','southeast');
end
sgtitle("Compensated cumulative power | continuous | ideal bandwidth");

%% Candidate specifications | illustrative minimum-order Butterworth responses
% Use a stable analytical magnitude response with bilinear prewarping.
% This is a specification screening step, NOT causal filtering or FIR design.
J=size(specs,1); assert(numel(specNames)==J,'Give each specification a name');
assert(selectedSpec>=1 && selectedSpec<=J && selectedSpec==round(selectedSpec),'Invalid selectedSpec');
assert(all(specs(:,1)>0 & specs(:,2)>specs(:,1) & specs(:,2)<Fs/2 & specs(:,3)>0 & specs(:,4)>specs(:,3)), ...
    'Invalid passband/stopband constraints.');
order=zeros(J,1); fc=order; actualAp=order; actualAs=order;
fPlot=linspace(0,min(40,Fs/2),6001)'; response=zeros(numel(fPlot),J);
retention=zeros(M,2,J); filteredPower=retention;
for j=1:J
    fp=specs(j,1); fst=specs(j,2); Ap=specs(j,3); As=specs(j,4);
    wp=tan(pi*fp/Fs); ws=tan(pi*fst/Fs);
    ep2=10^(Ap/10)-1; es2=10^(As/10)-1;
    order(j)=ceil(log(es2/ep2)/(2*log(ws/wp)));
    wc=wp/ep2^(1/(2*order(j))); fc(j)=Fs/pi*atan(wc);
    H2=butterPower(f,Fs,wc,order(j));
    response(:,j)=10*log10(max(butterPower(fPlot,Fs,wc,order(j)),realmin));
    actualAp(j)=-10*log10(butterPower(fp,Fs,wc,order(j)));
    actualAs(j)=-10*log10(butterPower(fst,Fs,wc,order(j)));
    for k=1:M
        filteredPower(k,:,j)=sum(Psensor(:,:,k).*H2,1)*df;
        retention(k,:,j)=100*filteredPower(k,:,j)./(sum(Psensor(:,:,k),1)*df);
    end
end
SpecTable=table(specNames',repmat(Fs,J,1),specs(:,1),specs(:,2),specs(:,2)-specs(:,1),specs(:,3),specs(:,4), ...
    order,fc,actualAp,actualAs,'VariableNames',{'Specification','Fs_Hz','Fpass_Hz','Fstop_Hz','Transition_Hz','Apass_dB','Astop_dB', ...
    'IllustrativeButterworthOrder','Butterworth3dB_Hz','LossAtFpass_dB','AttenuationAtFstop_dB'});
fprintf('\nCandidate specifications (illustrative IIR responses only):\n'); disp(SpecTable);
Summary=table(); TrialSummary=table();
basePower=reshape(sum(Psensor,1)*df,2,M)';
for s=1:2
    idle0=median(basePower(group==1,s));
    for j=1:J
        idleF=median(filteredPower(group==1,s,j));
        for c=1:numel(classes)
            ix=find(group==c); a=retention(ix,s,j); [lo,worst]=min(a);
            ratio=10*log10(median(filteredPower(ix,s,j))/idleF);
            ratio0=10*log10(median(basePower(ix,s))/idle0);
            row=table(specNames(j),classes(c),sensorNames(s),numel(ix),median(a),lo,R(ix(worst)).file,ratio,ratio-ratio0, ...
                'VariableNames',{'Specification','Class','Sensor','Trials','MedianRetained_pct','WorstRetained_pct','WorstFile','ClassToIdle_dB','GainVsUnfiltered_dB'});
            Summary=[Summary;row]; %#ok<AGROW>
        end
        for k=1:M
            row=table(specNames(j),R(k).class,R(k).file,sensorNames(s),retention(k,s,j),basePower(k,s),filteredPower(k,s,j), ...
                'VariableNames',{'Specification','Class','File','Sensor','Retained_pct','UnfilteredCompensatedPower','EstimatedFilteredPower'});
            TrialSummary=[TrialSummary;row]; %#ok<AGROW>
        end
    end
end
fprintf('\nRetention and active-to-idle power separation (estimated, not classification):\n'); disp(Summary);
% Candidate stationary attenuation: same summed-axis power definition.
NoiseSummary=table();
if ~isempty(Pstationary)
    for j=1:J
        H2=butterPower(f,Fs,tan(pi*fc(j)/Fs),order(j));
        for s=1:2
            cols=(s-1)*3+(1:3); P=sum(Pstationary(:,cols),2);
            loss=10*log10(sum(P)/max(sum(P.*H2),realmin));
            NoiseSummary=[NoiseSummary;table(specNames(j),sensorNames(s),loss, ...
                'VariableNames',{'Specification','Sensor','StationaryNoiseAttenuation_dB'})]; %#ok<AGROW>
        end
    end
    disp(NoiseSummary);
end

%% Figure 3 | Specification trade-offs
figure('Name','Candidate filter specifications','Color','w','Position',[60 60 1280 800]);
tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
nexttile([1 2]); hold on;
for j=1:J
    plot(fPlot,response(:,j),'Color',specColors(j,:),'LineWidth',1.8, ...
        'DisplayName',sprintf('%s (%g/%g Hz, N=%d)',specNames(j),specs(j,1),specs(j,2),order(j)));
end
% Reference mask for the selected proposal only (not the other candidates).
xline(specs(selectedSpec,1),'--k','Fpass','HandleVisibility','off');
xline(specs(selectedSpec,2),'--k','Fstop','HandleVisibility','off');
yline(-specs(selectedSpec,3),':k','-Apass','HandleVisibility','off');
yline(-specs(selectedSpec,4),':k','-Astop','HandleVisibility','off');
xlabel('Frequency (Hz)'); ylabel('Magnitude (dB)'); grid on; box on;
xlim([0 min(40,Fs/2)]); ylim([-80 2]); legend('Location','southwest');
title("Illustrative Butterworth responses | reference limits: "+specNames(selectedSpec));
for s=1:2
    nexttile; hold on;
    for c=1:numel(classes)
        values=reshape(retention(group==c,s,:),nnz(group==c),J);
        plot(1:J,median(values,1),'-o','Color',colors(c,:),'LineWidth',1.7,'DisplayName',classes(c));
    end
    worst=reshape(min(retention(group~=1,s,:),[],1),1,J);
    plot(1:J,worst,'k:d','LineWidth',1.7,'DisplayName','Worst active trial');
    xticks(1:J); xticklabels(cellstr(specNames)); xlim([0.8 J+0.2]); ylim([0 103]);
    ylabel('Estimated retained AC power (%)'); grid on; box on; title(sensorNames(s));
    legend('Location','best');
end
sgtitle('Filter specification screening | no final filter selected');

%% Save results for Filter Designer
writetable(SpecTable,fullfile(outputDir,'candidate_specifications.csv'));
writetable(Summary,fullfile(outputDir,'class_retention_and_power_ratio.csv'));
writetable(TrialSummary,fullfile(outputDir,'trial_retention.csv'));
if ~isempty(NoiseSummary), writetable(NoiseSummary,fullfile(outputDir,'stationary_noise_attenuation.csv')); end
fprintf('\nFilter Designer starting proposal: Fs=%.4f Hz, Fpass=%g Hz, Fstop=%g Hz, Apass=%g dB, Astop=%g dB.\n',Fs,specs(selectedSpec,:));
fprintf('Use identical constraints for FIR and IIR. Verify deployment Fs and causal behavior separately.\n');

%% Local functions
function [X,gate,startRest,n0]=compensateLocal(raw,fs,c,g0,init_s)
    % MATLAB port of the validated floating-point Python causal estimator.
    a=(raw(:,1:3)-c.accelBiasCounts).*c.accelScale*c.accelGPerCount;
    w=raw(:,4:6)*c.gyroDpsPerCount;
    n=size(a,1); n0=max(2,round(init_s*fs));
    assert(n>n0,'Insufficient samples for gravity initialization.');
    L=max(1,round(c.window_s*fs));
    am=movmean(a,[L-1 0],1);
    ar=sqrt(max(0,movmean(sum(a.^2,2),[L-1 0])-sum(am.^2,2)));
    wr=sqrt(movmean(sum((w-c.gyroBias_dps).^2,2),[L-1 0]));
    mag=abs(vecnorm(am,2,2)-1);
    gate=dwellLocal(wr<=c.gyroRMS_dps & ar<=c.accelVariation_g & mag<=c.accelNormTolerance_g,fs,c.window_s,c.dwell_s);
    strict=dwellLocal(wr<=c.biasGyroRMS_dps & ar<=c.biasAccelVariation_g & mag<=c.biasAccelNormTolerance_g,fs,c.window_s,c.biasDwell_s);
    a0=a(1:n0,:); w0=w(1:n0,:)-c.gyroBias_dps;
    g=mean(a0,1);
    startRest=sqrt(mean(sum(w0.^2,2)))<=c.gyroRMS_dps && ...
        sqrt(mean(sum((a0-g).^2,2)))<=c.accelVariation_g && abs(norm(g)-1)<=c.accelNormTolerance_g;
    g=a0(1,:);
    for i=2:n0
        omega=0.5*(w0(i,:)+w0(i-1,:))*(pi/180/fs);
        g=g-cross(omega,g)+a0(i,:);
    end
    assert(norm(g)>1e-8,'Gravity initialization indeterminate.'); g=g/norm(g);
    X=nan(n,6); bias=c.gyroBias_dps;
    gain=1-exp(-1/(fs*c.gravityTau_s)); motionGain=1-exp(-1/(fs*c.gravityMotionTau_s)); bgain=1-exp(-1/(fs*c.gyroBiasTau_s));
    for i=n0+1:n
        if strict(i), bias=bias+bgain*(w(i,:)-bias); end
        omega=(0.5*(w(i,:)+w(i-1,:))-bias)*(pi/180/fs);
        g=g-cross(omega,g); g=g/norm(g);
        an=norm(a(i,:));
        if an>1e-8 && abs(an^2-1)<.16
            target=a(i,:)/an;
            conf=max(0,1-(wr(i)/16)^2)*max(0,1-(ar(i)/.10)^2) ...
                *max(0,1-((sum(am(i,:).^2)-1)/.16)^2) ...
                *max(0,1-((an^2-1)/.16)^2)*max(0,1-(norm(target-g)/.10)^2);
            quiet=gate(i) && wr(i)<4 && ar(i)<.025 && mag(i)<.02;
            if quiet
                if i-1<round(2.5*fs), conf=1; else, conf=max(conf,.05); end
            end
            if quiet, k=gain; else, k=motionGain; end
            g=g+k*conf*(target-g); g=g/norm(g);
        end
        X(i,:)=[(a(i,:)-g)*g0,w(i,:)-bias];
    end
    gate(1:n0)=false; % initialization produces no valid compensated output
end

function gate=dwellLocal(ok,fs,window_s,dwell_s)
    gate=false(size(ok)); count=0;
    for i=1:numel(ok)
        if i-1>=floor(window_s*fs) && ok(i), count=count+1; else, count=0; end
        gate(i)=count>=round(dwell_s*fs);
    end
end

function z=recordLocal(cls,c,file,raw,X,fs,clip,hasIDs,startRest,gatePct)
    n=size(X,1); assert(all(isfinite(X),'all'),'Invalid compensated window.');
    z=struct('class',cls,'classIndex',c,'file',file,'n',n,'span',(n-1)/fs, ...
        'fsPC',fs,'tPC',(0:n-1)'/fs,'raw',raw,'X',X,'clip',clip, ...
        'hasIDs',hasIDs,'startRest',startRest,'gatePct',gatePct);
end

function A=auditLocal(cls,file,n,span,fs,batches,clip,startRest,gatePct,status)
    A=table(cls,file,n,span,fs,batches,clip,startRest,gatePct,status, ...
        'VariableNames',{'Class','File','Samples','PCSpan_s','PCReceiveHz','EqualAdjacentPCtimes','RailValues','StartupRestLike','GravityCorrection_pct','Status'});
end

function [R,Audit,stationary]=loadContinuousLocal(session,classes,reps,cal,g0,referenceHz,rateTolerance)
    assert(isfile(fullfile(session,'session.json')),'Calibration session not found: %s',session);
    R=struct([]); Audit=table(); stationary={};
    files=dir(fullfile(session,'*','*','*.json'));
    % Ignore rejected, stale or manually mismatched metadata; retain one valid
    % accepted attempt per task. Sorted paths select the latest attempt.
    accepted=containers.Map('KeyType','char','ValueType','any');
    [~,ix]=sort(string(fullfile({files.folder},{files.name}))); files=files(ix);
    for k=1:numel(files)
        m=jsondecode(fileread(fullfile(files(k).folder,files(k).name)));
        [~,folder]=fileparts(files(k).folder); [~,base]=fileparts(files(k).name);
        if ~strcmp(m.status,'accepted') || ~strcmp(folder,m.task.id) || ...
                ~strcmp(m.csv,[base '.csv']) || ~isfile(fullfile(files(k).folder,m.csv)), continue; end
        if ~m.quality.sequence_verified || any(structfun(@(v) v~=0,m.stream_errors)), continue; end
        if ~strcmp(m.protocol,'crc') || m.nominal_odr_hz~=833, continue; end
        accepted(m.task.id)={fullfile(files(k).folder,m.csv),m};
    end
    keys0=sort(keys(accepted));
    for k=1:numel(keys0)
        entry=accepted(keys0{k}); path=entry{1}; m=entry{2}; stage=string(m.task.stage);
        if ~any(stage==["gesture","hand","table"]), continue; end
        if stage=="gesture" && ~ismember(m.task.repetition,reps), continue; end
        if stage=="hand" && isempty(reps), continue; end
        cls="idle"; if stage=="gesture", cls=string(m.task.gesture); end
        c=find(classes==cls,1); file=string(m.csv); status="Accepted";
        n=0; span=NaN; fs=NaN; batches=NaN; clip=NaN; startRest=false; gatePct=NaN;
        block=struct([]);
        try
            T=readtable(path); raw=double(T{:,{'ax','ay','az','gx','gy','gz'}}); t=double(T.time_s(:)); n=height(T);
            span=t(end)-t(1); fs=double(m.quality.host_rate_hz); batches=nnz(diff(t)==0); clip=nnz(raw<=-32768 | raw>=32767);
            assert(n==m.quality.samples && all(isfinite([t,raw]),'all') && all(diff(t)>=0),'Invalid recording or metadata count.');
            assert(all(raw(:)>=-32768 & raw(:)<=32767 & raw(:)==round(raw(:))),'Invalid raw counts.');
            assert(abs(fs/referenceHz-1)<=rateTolerance,'Unexpected effective rate.');
            assert(~any(abs(raw(:))>=32700),'Near-saturation values; excluded from specification design.');
            [X,gate,startRest,n0]=compensateLocal(raw,fs,cal,g0,cal.continuousInit_s);
            gatePct=100*mean(gate(n0+1:end));
            if stage=="table"
                assert(span>=50,'Short table reference.'); stationary{end+1}=X(n0+1:end,:); %#ok<AGROW>
            elseif stage=="hand"
                % One comparable 3-second idle window per capture, after warmup.
                jj=(n0+1):min(n,n0+round(3*fs));
                assert(numel(jj)>=round(2.5*fs),'Short handheld idle recording.');
                block=[block;recordLocal(cls,c,file,raw(jj,:),X(jj,:),fs,clip,true,startRest,100*mean(gate(jj)))]; %#ok<AGROW>
            else
                % Compensation runs across the entire block including idle gaps.
                % Cue boundaries are used only for PSD windows, never as estimator input.
                for h=1:numel(m.phases)
                    ph=m.phases(h);
                    if ~startsWith(string(ph.label),cls+"_"), continue; end
                    jj=(double(ph.first_row)+1):double(ph.end_row_exclusive);
                    assert(~isempty(jj) && jj(1)>n0 && jj(end)<=n,'Invalid phase bounds.');
                    label=string(m.task.id)+"/"+string(ph.label);
                    block=[block;recordLocal(cls,c,label,raw(jj,:),X(jj,:),fs,clip,true,startRest,100*mean(gate(jj)))]; %#ok<AGROW>
                end
            end
            if stage~="table"
                assert(~isempty(block),'No design windows in accepted source block.');
                R=[R;block]; %#ok<AGROW>
            end
        catch ME
            status="Excluded: "+string(ME.message);
        end
        Audit=[Audit;auditLocal(cls,file,n,span,fs,batches,clip,startRest,gatePct,status)]; %#ok<AGROW>
    end
end

function H2=butterPower(f,Fs,wc,N)
    % log-domain computation avoids overflow near Nyquist.
    q=tan(pi*min(max(f,0),Fs/2)/Fs)/wc;
    q=max(q,0); a=2*N*log(q); H2=exp(-max(a,0))./(1+exp(-abs(a)));
    H2(f==0)=1; H2(f>=Fs/2)=0;
end
function P=welchLocal(X,Fs,L,overlapFraction)
    n=size(X,1); hop=max(1,round(L*(1-overlapFraction))); starts=1:hop:(n-L+1);
    % Include last complete window so the end of a short gesture is represented.
    if starts(end)~=n-L+1, starts(end+1)=n-L+1; end
    w=0.5-0.5*cos(2*pi*(0:L-1)'/L); P=zeros(L/2+1,size(X,2));
    for start=starts
        Y=fft(X(start:start+L-1,:).*w,L,1); Q=abs(Y(1:L/2+1,:)).^2/(Fs*sum(w.^2));
        Q(2:end-1,:)=2*Q(2:end-1,:); P=P+Q;
    end
    P=P/numel(starts);
end
function C=cumulativeLocal(P)
    cp=cumsum(P,1); total=cp(end,:); C=cp./total; C(:,total<=0)=NaN;
end
