function export_reference(case_id, output_root)
%EXPORT_REFERENCE Export an unmodified-source, instrumented SPS reference.
% Example: export_reference('B0', fullfile(pwd, 'openmodelica_vsg', 'data', 'reference'))
% Requires a MATLAB release with Simulink and Specialized Power Systems.

if nargin < 1, case_id = 'B0'; end
if nargin < 2
    here = fileparts(mfilename('fullpath'));
    output_root = fullfile(fileparts(here), 'data', 'reference');
end
case_id = upper(char(case_id));
assert(ismember(case_id, {'B0','F0','L5','L10','L20'}), 'Unsupported case');
here = fileparts(mfilename('fullpath'));
project = fileparts(fileparts(here));
source_dir = fullfile(project, 'IEEEcase39_全VSG');
source_slx = fullfile(source_dir, 'NE39bus.slx');
source_data = fullfile(source_dir, 'NE39bus_data.m');
assert(isfile(source_slx) && isfile(source_data), 'Source SLX or data script missing');
assert(strcmpi(sha256(source_slx), 'd69a84e7d3b55cb824bf5b464734d18759f387b44cabc3fd033e91313891ce98'), 'Unexpected source SLX');
assert(strcmpi(sha256(source_data), 'e47ab79fa8824d8bfa4c36ad05b086b6bebbcb6be6266f7c8987debab0a88ea2'), 'Unexpected source data script');
out_dir = fullfile(output_root, case_id);
if ~isfolder(out_dir), mkdir(out_dir); end
work_dir = tempname;
mkdir(work_dir);
copy_slx = fullfile(work_dir, 'NE39bus.slx');
copyfile(source_slx, copy_slx);
old_dir = pwd;
cleanup = onCleanup(@() finish(old_dir, work_dir)); %#ok<NASGU>
cd(source_dir); % The source PreLoadFcn calls NE39bus_data by name.
load_system(copy_slx);
model = 'NE39bus';
fault = sid_path(model, 2725);
if strcmp(case_id, 'F0')
    set_param(fault, 'FaultA','on','FaultB','on','FaultC','on', ...
        'GroundFault','on','InitialStates','0','SwitchTimes','[10 10.7]');
    stop_time = 20;
    insert_fault_current_meter(model, fault);
else
    set_param(fault, 'FaultA','off','FaultB','off','FaultC','off');
    stop_time = 11;
end

injection = struct('enabled',false);
if startsWith(case_id, 'L')
    fraction = str2double(case_id(2:end))/100;
    injection = add_load_step(model, fraction);
end

signals = instrument(model);
set_param(model, 'StopTime',num2str(stop_time), 'ReturnWorkspaceOutputs','on');
save_system(model, copy_slx);
metadata = struct();
metadata.schema_version = 1;
metadata.case_id = case_id;
metadata.status = 'prepared';
metadata.source_slx_sha256 = sha256(source_slx);
metadata.source_data_sha256 = sha256(source_data);
metadata.instrumented_copy_sha256 = sha256(copy_slx);
metadata.matlab_script_sha256 = sha256([mfilename('fullpath') '.m']);
metadata.matlab_version = version;
metadata.products = ver;
metadata.initialization_mode = 'source_startup';
metadata.initialization_note = 'PreLoadFcn plus source block initial states; steady-state operating point not asserted';
metadata.fault = struct('enabled',strcmp(case_id,'F0'),'switch_times_s',[10 10.7]);
metadata.load_step = injection;
metadata.solver = get_param(model,'Solver');
metadata.relative_tolerance = get_param(model,'RelTol');
metadata.fixed_step = get_param(model,'FixedStep');
metadata.powergui = mask_values(sid_path(model,770), {'SimulationMode','SampleTime','SolverType','frequency','x0status'});
metadata.logged_signals = signals;
metadata.units = struct('time','s','omega','rad/s','theta','rad', ...
    'frequency','Hz','bus_voltage','V instantaneous line-to-line', ...
    'vsg_voltage','V instantaneous phase-to-ground','current','A instantaneous phase', ...
    'power','W instantaneous three-phase','reactive_power','var instantaneous three-phase', ...
    'fault_current','A instantaneous phase');
metadata.resample_interval_s = 1e-4;
metadata.event_sample_selection = 'last raw row at repeated timestamp (right-continuous)';
write_json(fullfile(out_dir,'metadata.json'), metadata);

try
    sim_out = sim(model, 'StopTime',num2str(stop_time));
    save(fullfile(out_dir,'native.mat'), 'sim_out', '-v7.3');
    t = (0:metadata.resample_interval_s:stop_time).';
    T = table(t, 'VariableNames', {'time_s'});
    for k = 1:numel(signals)
        x = sim_out.get(signals(k).workspace_variable);
        assert(isa(x,'timeseries'), 'Missing timeseries: %s', signals(k).name);
        raw = x.Data;
        assert(isnumeric(raw) && isreal(raw), ...
            'Expected real numeric samples: %s', signals(k).name);
        n = numel(x.Time);
        if size(raw,1) == n
            y = reshape(double(raw),n,[]);
        elseif size(raw,ndims(raw)) == n
            y = reshape(double(raw),[],n).';
        else
            error('Unexpected time dimension: %s',signals(k).name);
        end
        assert(size(y,2) == signals(k).width, 'Unexpected signal width: %s', signals(k).name);
        sample_time = double(x.Time(:));
        assert(all(diff(sample_time)>=0), 'Nonmonotone source time: %s',signals(k).name);
        [unique_time, kept] = unique(sample_time,'last');
        assert(numel(unique_time)>=2, 'Too few unique source times: %s',signals(k).name);
        yi = interp1(unique_time, y(kept,:), t, 'linear', NaN);
        for j = 1:signals(k).width
            if signals(k).width == 1
                col = signals(k).name;
            else
                col = sprintf('%s_%s', signals(k).name, char('a'+j-1));
            end
            T.(col) = yi(:,j);
        end
    end
    assert(all(isfinite(T{:,:}), 'all'), 'Nonfinite or incomplete exported samples');
    writetable(T, fullfile(out_dir,'signals.csv'));
    metadata.status = 'completed';
    metadata.samples = height(T);
    metadata.csv_sha256 = sha256(fullfile(out_dir,'signals.csv'));
    metadata.native_mat_sha256 = sha256(fullfile(out_dir,'native.mat'));
    write_json(fullfile(out_dir,'metadata.json'), metadata);
catch err
    metadata.status = 'failed';
    metadata.error = getReport(err, 'extended', 'hyperlinks','off');
    write_json(fullfile(out_dir,'metadata.json'), metadata);
    rethrow(err);
end
end

function signals = instrument(model)
signals = struct('name',{},'workspace_variable',{},'sid',{},'port',{},'width',{});
for bus = 1:39
    b = sid_path(model, bus_sid(bus));
    assert(strcmp(get_param(b,'Name'),num2str(bus)), 'Bus SID/name mismatch');
    assert(strcmp(get_param(b,'VoltageMeasurement'),'phase-to-phase'));
    signals(end+1) = tap(b,1,sprintf('bus%02d_vllabc_v',bus),3); %#ok<AGROW>
end
parent_sids = [2772 2336 2376 2457 2417 2537 2497 2164 2577 2256];
for i = 1:10
    parent = sid_path(model,parent_sids(i));
    ctrl = one_child(parent,'VSG');
    vi = one_child(parent,sprintf('Three-Phase\nV-I Measurement1'));
    power = one_child(parent,sprintf('Power\n(3ph, Instantaneous)1'));
    prefix = sprintf('vsg%02d_',i);
    signals(end+1) = tap(ctrl,1,[prefix 'omega_rad_s'],1); %#ok<AGROW>
    signals(end+1) = tap(ctrl,2,[prefix 'theta_rad'],1); %#ok<AGROW>
    signals(end+1) = tap(vi,1,[prefix 'vabc_v'],3); %#ok<AGROW>
    signals(end+1) = tap(vi,2,[prefix 'iabc_a'],3); %#ok<AGROW>
    signals(end+1) = tap(power,1,[prefix 'p_w'],1); %#ok<AGROW>
    signals(end+1) = tap(power,2,[prefix 'q_var'],1); %#ok<AGROW>
end
step_vi = [model '/reference_step_vi'];
if getSimulinkBlockHandle(step_vi) ~= -1
    signals(end+1) = tap(step_vi,2,'step_branch_iabc_a',3); %#ok<AGROW>
end
fault_vi = [model '/reference_fault_vi'];
if getSimulinkBlockHandle(fault_vi) ~= -1
    signals(end+1) = tap(fault_vi,2,'fault_branch_iabc_a',3); %#ok<AGROW>
end
end

function insert_fault_current_meter(model, fault)
% Fault SID 2725 LConn:1..3 are connected to measurement SID 28 RConn:1..3.
% Delete only each leaf segment at the fault terminal, then put an ideal
% SPS V-I Measurement in series. Fail if the expected topology has changed.
bus = sid_path(model,28);
assert(strcmp(get_param(bus,'Name'),'31'),'Unexpected fault-side bus');
vi_source = get_param(sid_path(model,767),'ReferenceBlock');
meter = [model '/reference_fault_vi'];
add_block(vi_source,meter,'Position',[600 1750 640 1830]);
set_param(meter,'VoltageMeasurement','no','CurrentMeasurement','yes');
fp = get_param(fault,'PortHandles');
bp = get_param(bus,'PortHandles');
mp = get_param(meter,'PortHandles');
lines = get_param(fault,'LineHandles');
assert(numel(fp.LConn)>=3 && numel(bp.RConn)>=3 && numel(mp.LConn)>=3 && ...
    numel(mp.RConn)>=3 && numel(lines.LConn)>=3, 'Fault port layout differs');
for phase = 1:3
    assert(lines.LConn(phase) ~= -1,'Fault phase connection missing');
    delete_line(lines.LConn(phase));
    remaining = get_param(bus,'LineHandles');
    assert(remaining.RConn(phase) ~= -1, ...
        'Deleting fault leaf removed the shared bus connection');
    add_line(model,bp.RConn(phase),mp.LConn(phase),'autorouting','on');
    add_line(model,mp.RConn(phase),fp.LConn(phase),'autorouting','on');
end
end

function s = tap(block, port, name, width)
parent = get_param(block,'Parent');
sink_name = ['ref_log_' name];
sink = [parent '/' sink_name];
pos = get_param(block,'Position');
add_block('simulink/Sinks/To Workspace',sink, ...
    'VariableName',sink_name,'SaveFormat','Timeseries', ...
    'MaxDataPoints','inf','Decimation','1', ...
    'Position',[pos(3)+90 pos(2)+port*35 pos(3)+190 pos(2)+port*35+25]);
a = get_param(block,'PortHandles'); b = get_param(sink,'PortHandles');
assert(numel(a.Outport)>=port, 'Missing requested output: %s port %d',block,port);
add_line(parent,a.Outport(port),b.Inport(1),'autorouting','on');
s = struct('name',name,'workspace_variable',sink_name, ...
    'sid',get_param(block,'SID'),'port',port,'width',width);
end

function injection = add_load_step(model, fraction)
% Source XML: load SID 1914 has the largest ActivePower, 522 MW, connected
% to bus 8 measurement SID 41. It is grounded Y, QL=QC=0. LoadType is a
% load-flow initialization setting; the SPS circuit runs as parallel RLC.
original = sid_path(model,1914);
bus = sid_path(model,41);
assert(strcmp(get_param(original,'ActivePower'),'522e6'));
assert(strcmp(get_param(original,'LoadType'),'constant PQ'));
assert(strcmp(get_param(bus,'Name'),'8'));
loadlib = get_param(original,'ReferenceBlock');
loadblock = [model '/reference_added_load'];
add_block(loadlib,loadblock,'Position',[520 1880 580 1940]);
set_param(loadblock,'Configuration',get_param(original,'Configuration'), ...
    'NominalVoltage',get_param(original,'NominalVoltage'), ...
    'NominalFrequency',get_param(original,'NominalFrequency'), ...
    'LoadType',get_param(original,'LoadType'), ...
    'ActivePower',sprintf('%.17g',522e6*fraction), ...
    'InductivePower','0','CapacitivePower','0');
load_system('powerlib');
candidates = find_system('powerlib','LookUnderMasks','all', ...
    'FollowLinks','on','Name','Three-Phase Breaker');
assert(~isempty(candidates),'SPS Three-Phase Breaker unavailable');
breaker = [model '/reference_load_breaker'];
add_block(candidates{1},breaker,'Position',[400 1880 460 1940]);
set_required(breaker,'InitialState','open');
set_required(breaker,'SwitchTimes','1');
set_required(breaker,'External','off');
set_required(breaker,'BreakerResistance','0.001');
set_required(breaker,'SnubberResistance','1e6');
set_required(breaker,'SnubberCapacitance','inf');
set_required(breaker,'SwitchA','on');
set_required(breaker,'SwitchB','on');
set_required(breaker,'SwitchC','on');
vi_source = get_param(sid_path(model,767),'ReferenceBlock');
step_vi = [model '/reference_step_vi'];
add_block(vi_source,step_vi,'Position',[470 1880 510 1940]);
set_param(step_vi,'VoltageMeasurement','no','CurrentMeasurement','yes');
bp = get_param(bus,'PortHandles'); xp = get_param(breaker,'PortHandles');
mp = get_param(step_vi,'PortHandles'); lp = get_param(loadblock,'PortHandles');
assert(numel(bp.RConn)>=3 && numel(xp.LConn)>=3 && numel(xp.RConn)>=3 && ...
    numel(mp.LConn)>=3 && numel(mp.RConn)>=3 && numel(lp.LConn)>=3, ...
    'Unexpected three-phase conserving port layout');
for phase = 1:3
    add_line(model,bp.RConn(phase),xp.LConn(phase),'autorouting','on');
    add_line(model,xp.RConn(phase),mp.LConn(phase),'autorouting','on');
    add_line(model,mp.RConn(phase),lp.LConn(phase),'autorouting','on');
end
injection = struct('enabled',true,'bus',8,'source_load_sid',1914, ...
    'source_p_w',522e6,'source_ql_var',0,'source_qc_var',0, ...
    'fraction',fraction,'added_p_w',522e6*fraction, ...
    'added_ql_var',0,'added_qc_var',0,'switch_time_s',1, ...
    'breaker_initial_state','open','load_flow_type','constant PQ', ...
    'dynamic_load_semantics','constant impedance parallel RLC', ...
    'breaker_ron_ohm',0.001,'breaker_rs_ohm',1e6, ...
    'breaker_cs_f','inf','breaker_closed_effective_ohm',1/(1/0.001+1/1e6), ...
    'breaker_open_effective_ohm',1e6, ...
    'new_branch_initial_storage','SPS load and breaker defaults; inspect effective mask settings');
injection.effective_load = mask_values(loadblock, {'Configuration','NominalVoltage', ...
    'NominalFrequency','LoadType','ActivePower','InductivePower','CapacitivePower'});
injection.effective_breaker = mask_values(breaker, {'InitialState','SwitchTimes', ...
    'External','BreakerResistance','SnubberResistance','SnubberCapacitance', ...
    'SwitchA','SwitchB','SwitchC'});
end

function set_required(block, key, value)
params = get_param(block,'DialogParameters');
assert(isfield(params,key), 'Missing SPS mask parameter %s on %s',key,block);
set_param(block,key,value);
end

function p = one_child(parent,name)
x = find_system(parent,'SearchDepth',1,'LookUnderMasks','all','Name',name);
x = x(~strcmp(x,parent));
assert(numel(x)==1,'Expected one child named %s in %s',name,parent);
p = x{1};
end

function p = sid_path(model,sid)
h = Simulink.ID.getHandle(sprintf('%s:%d',model,sid));
assert(ishandle(h),'Missing SLX SID %d',sid);
p = getfullname(h);
end

function sid = bus_sid(bus)
ids = [1 25 1903 37 38 39 40 41 42 2 3 4 5 6 7 8 9 10 11 13 ...
    14 15 16 17 18 21 22 23 24 27 28 29 30 31 32 33 34 35 36];
sid = ids(bus);
end

function result = mask_values(block,keys)
result = struct();
params = get_param(block,'DialogParameters');
for k = 1:numel(keys)
    if isfield(params,keys{k}), result.(keys{k}) = get_param(block,keys{k}); end
end
end

function write_json(path,value)
fid = fopen(path,'w'); assert(fid>0,'Cannot write %s',path);
c = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'%s\n',jsonencode(value));
end

function hex = sha256(path)
fid = fopen(char(path),'rb'); assert(fid>0,'Cannot read %s',path);
c = onCleanup(@() fclose(fid)); %#ok<NASGU>
md = java.security.MessageDigest.getInstance('SHA-256');
while true
    bytes = fread(fid,1048576,'*uint8');
    if isempty(bytes), break; end
    md.update(bytes);
end
hex = lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]));
end

function finish(old_dir,work_dir)
try, close_system('NE39bus',0); catch, end
cd(old_dir);
if isfolder(work_dir), rmdir(work_dir,'s'); end
end
