function export_effective_parameters(output_file)
%EXPORT_EFFECTIVE_PARAMETERS Query loaded Simulink/SPS values, not SLX guesses.
% Run with a MATLAB release that supports this model's SPS blocks.
here = fileparts(mfilename('fullpath'));
project = fileparts(fileparts(here));
source_dir = fullfile(project,'IEEEcase39_全VSG');
slx = fullfile(source_dir,'NE39bus.slx');
data = fullfile(source_dir,'NE39bus_data.m');
if nargin < 1
    output_file = fullfile(fileparts(here),'data','reference','effective_parameters.json');
end
assert(isfile(slx) && isfile(data),'Source files unavailable');
old_dir = pwd;
cleanup = onCleanup(@() finish(old_dir)); %#ok<NASGU>
cd(source_dir);
load_system(slx);
model = 'NE39bus';
report = struct();
report.schema_version = 1;
report.status = 'collected_from_loaded_model';
report.source_slx_sha256 = sha256(slx);
report.source_data_sha256 = sha256(data);
report.matlab_version = version;
report.products = ver;
report.preload_fcn = get_param(model,'PreLoadFcn');
report.solver = values(model, {'Solver','RelTol','AbsTol','MaxStep','FixedStep', ...
    'StartTime','StopTime','SaveInitialState','SaveFinalState','LoadInitialState'});
powergui = by_sid(model,770);
report.powergui = block_report(powergui);
report.powergui_initialization = values(powergui, {'SimulationMode','SampleTime', ...
    'SolverType','frequency','x0status','x0','StartTime','cycles','Iterations', ...
    'ErrMax','AutomaticDiscreteSolvers','Pbase'});
fault = by_sid(model,2725);
report.fault = block_report(fault);
report.fault_parameters = values(fault, {'InitialStates','FaultA','FaultB', ...
    'FaultC','GroundFault','SwitchTimes','FaultResistance', ...
    'GroundResistance','SnubberResistance','SnubberCapacitance'});
subsystems = [2772 2336 2376 2457 2417 2537 2497 2164 2577 2256];
report.controlled_voltage_sources = repmat(struct('sid','','path','', ...
    'block',struct()),1,30);
source_index = 0;
for i = 1:10
    parent = by_sid(model,subsystems(i));
    for name = {'A1','B1','C1'}
        source_index = source_index + 1;
        source = [parent '/' name{1}];
        assert(getSimulinkBlockHandle(source) ~= -1,'Controlled source missing');
        row = block_report(source);
        assert(contains(row.source_block,'Controlled Voltage Source'), ...
            'Unexpected SPS source at %s',source);
        report.controlled_voltage_sources(source_index).sid = row.sid;
        report.controlled_voltage_sources(source_index).path = source;
        report.controlled_voltage_sources(source_index).block = row;
    end
end
report.vsg_controls = repmat(struct('vsg',0,'parent_sid',0, ...
    'blocks',[],'sum_ports',[]),1,10);
for i = 1:10
    parent = by_sid(model,subsystems(i));
    ctrl = [parent '/VSG'];
    assert(getSimulinkBlockHandle(ctrl) ~= -1,'VSG control child absent');
    target = [by_sid(model,2772) '/VSG'];
    if i == 1, assert(strcmp(ctrl,target)); end
    children = find_system(ctrl,'SearchDepth',1,'LookUnderMasks','all','FollowLinks','off');
    rows = struct('sid',{},'path',{},'type',{},'parameters',{});
    sumrows = struct('sid',{},'path',{},'inputs',{}, ...
        'connected',{},'unconnected_count',{});
    for j = 1:numel(children)
        b = children{j};
        if strcmp(b,ctrl), continue; end
        type = get_param(b,'BlockType');
        if ismember(type,{'TransferFcn','Gain','Sum','Constant'})
            row = struct('sid',get_param(b,'SID'),'path',b,'type',type, ...
                'parameters',struct());
            if strcmp(type,'TransferFcn')
                row.parameters = values(b,{'Numerator','Denominator','InitialStates'});
            elseif strcmp(type,'Sum')
                row.parameters = values(b,{'Inputs','IconShape'});
                sumrows(end+1) = sum_port_report(b); %#ok<AGROW>
            elseif strcmp(type,'Gain')
                row.parameters = values(b,{'Gain'});
            else
                row.parameters = values(b,{'Value'});
            end
            rows(end+1) = row; %#ok<AGROW>
        end
    end
    report.vsg_controls(i).vsg = i;
    report.vsg_controls(i).parent_sid = subsystems(i);
    report.vsg_controls(i).blocks = rows;
    report.vsg_controls(i).sum_ports = sumrows;
end
report.model_diagnostics = values(model, {'UnconnectedInputMsg', ...
    'UnconnectedOutputMsg','UnconnectedLineMsg','AlgebraicLoopMsg'});
report.note = ['The sum-port connected flags describe diagram wiring only. ', ...
    'Effective numerical behavior of an unconnected input requires a ', ...
    'compiled/runtime probe and is not inferred by this exporter.'];
folder = fileparts(output_file);
if ~isfolder(folder), mkdir(folder); end
fid = fopen(output_file,'w'); assert(fid>0,'Cannot write output');
writer = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'%s\n',jsonencode(report));
end

function row = sum_port_report(block)
p = get_param(block,'PortHandles');
line = get_param(block,'LineHandles');
assert(numel(p.Inport)==numel(line.Inport),'Sum port/line count mismatch');
connected = line.Inport ~= -1;
row = struct('sid',get_param(block,'SID'),'path',block, ...
    'inputs',get_param(block,'Inputs'), ...
    'connected',logical(connected),'unconnected_count',sum(~connected));
end

function report = block_report(block)
report = struct('sid',get_param(block,'SID'),'path',block, ...
    'block_type',get_param(block,'BlockType'),'source_block','', ...
    'mask_values',struct());
if isfield(get_param(block,'ObjectParameters'),'ReferenceBlock')
    report.source_block = get_param(block,'ReferenceBlock');
end
params = get_param(block,'DialogParameters');
if isempty(params), return; end
names = fieldnames(params);
report.mask_values = values(block,names);
end

function result = values(block,names)
result = struct();
available = get_param(block,'ObjectParameters');
dialog = get_param(block,'DialogParameters');
for i = 1:numel(names)
    key = names{i};
    if ~isfield(available,key) && (isempty(dialog) || ~isfield(dialog,key))
        continue;
    end
    entry = struct('expression','','evaluated','','evaluation_error','');
    try
        entry.expression = printable(get_param(block,key));
    catch err
        entry.evaluation_error = err.message;
    end
    try
        entry.evaluated = printable(get_param(block,['value@' key]));
    catch err
        if isempty(entry.evaluation_error)
            entry.evaluation_error = err.message;
        end
    end
    result.(key) = entry;
end
end

function s = printable(x)
if ischar(x), s = x;
elseif isstring(x), s = char(x);
elseif isnumeric(x) || islogical(x), s = mat2str(x);
else, s = class(x);
end
end

function block = by_sid(model,sid)
h = Simulink.ID.getHandle(sprintf('%s:%d',model,sid));
assert(ishandle(h),'Missing SID %d',sid);
block = getfullname(h);
end

function hex = sha256(path)
fid = fopen(path,'rb'); assert(fid>0,'Cannot read file');
c = onCleanup(@() fclose(fid)); %#ok<NASGU>
md = java.security.MessageDigest.getInstance('SHA-256');
while true
    bytes = fread(fid,1048576,'*uint8');
    if isempty(bytes), break; end
    md.update(bytes);
end
hex = lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]));
end

function finish(old_dir)
try, close_system('NE39bus',0); catch, end
cd(old_dir);
end
