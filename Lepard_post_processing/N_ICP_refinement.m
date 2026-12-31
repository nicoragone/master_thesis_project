
function N_ICP_refinement()
% N_ICP_REFINEMENT
% Execute non-rigid ICP registration on Lepard predictions.
%
% The function loads the correspondence data, associates each prediction
% with its target point cloud, performs non-rigid ICP and saves both
% the deformed source points and registration execution times.

    %% Define project paths

    script_dir = fileparts(mfilename('fullpath'));
    project_dir = fileparts(script_dir);

    correspondences_path = fullfile(script_dir, "correspondences.mat");

    predictions_dir = fullfile( ...
        project_dir, "LepardTests", "2711_med_res");

    targets_dir = fullfile( ...
        project_dir, "Dataset", "Clouds_for_lepard", "Model27");

    output_dir = fullfile( ...
        project_dir, "Dataset", "Lepard_nr_icp_results");

    if ~exist(output_dir, 'dir')
        mkdir(output_dir);
    end

    %% Load correspondence data

    data = load(correspondences_path, "correspondences");
    correspondences = data.correspondences;

    %% Configure registration

    Options.useNormals = 1;
    Options.plot = 0;
    Options.landmarks = 0;

    ls_source = [];
    ls_target = [];

    %% Execute registration

    times = cell(size(correspondences, 1), 2);

    for i = 1:size(correspondences, 1)

        % Load source point cloud
        num_pred = string(correspondences{i, 2});

        filename_src = fullfile( ...
            predictions_dir, ...
            "prediction_" + num_pred + ".ply");

        src = pcread(filename_src);

        Source.faces = [];
        Source.vertices = src.Location;
        Source.normals = src.Normal;

        % Load target point cloud
        tgt_label = string(correspondences{i, 1});

        filename_tgt = fullfile( ...
            targets_dir, tgt_label + ".ply");

        tgt = pcread(filename_tgt);

        Target.faces = [];
        Target.vertices = tgt.Location;
        Target.normals = tgt.Normal;

        % Perform non-rigid ICP
        start_time = tic;

        [src_def_pts, X] = nricp_landmarks( ...
            Source, Target, Options, ls_source, ls_target);

        registration_time = toc(start_time);

        % Save deformed source points
        points_output_path = fullfile( ...
            output_dir, tgt_label + ".mat");

        save(points_output_path, "src_def_pts");

        % Store registration time
        times{i, 1} = "prediction_" + num_pred;
        times{i, 2} = registration_time;

    end

    %% Save registration times

    times_output_path = fullfile(output_dir, "times_nicp.mat");
    save(times_output_path, "times");

end
