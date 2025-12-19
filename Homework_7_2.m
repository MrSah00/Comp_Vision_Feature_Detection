%% Adaptive Non-Maximal Suppression (ANMS)

% 1 - Read image
I = imread("L06 sunflower.png");
N = 100; % Number of interest points
selectedCorners = anms_corners(I, N);
% 10 - Display the coordinates of ANMS corners detected
disp("Selected ANMS corners Detected:");
disp(selectedCorners);

function selectedCorners = anms_corners(I, N)
    Igray = im2gray(I);
    % 2 - Detect corners using the Harris corner detector
    corners = detectHarrisFeatures(Igray);
    % Extract corner locations and their strengths
    cornerLocations = corners.Location;
    cornerStrengths = corners.Metric;
    % 3 - Sort corners based on intensity metric
    [sortedStrengths, idx] = sort(cornerStrengths, 'descend');
    sortedLocations = cornerLocations(idx, :);
    numCorners = length(sortedStrengths);
    % 4 - Initialize radius vector (rad)
    rad = zeros(numCorners, 1); 
    % Set the radius of first element to infinity
    rad(1) = inf; 
    % 5 - Loop corners from second to last one
    for i = 2:numCorners
        % Set current corner as c1
        c1 = sortedLocations(i, :);
        % 5.1 - Loop corners from 1 to i
        tmp_dist = zeros(i-1,1); % Initialized tmp_dist
        for j = 1:i-1
            % Set stronger corners as c2
            c2 = sortedLocations(j, :);
            % 5.1.1 - Calculate Euclidian distance between c1 and c2
            tmp_dist(j) = pdist2(c1, c2,"euclidean");
        end % 5.2 - End loop
        % 5.3 - Assign the radius for c1 as the minum of tmp_dist
        rad(i) = min(tmp_dist);
    end
    % 6 - Sort radius by decreasing values
    [~, idxRad] = sort(rad, 'descend');
    % 7 - Select the top N corners
    N = min(N, numCorners); % N cannot be more than numCorners
    selectedCorners = sortedLocations(idxRad(1:N), :);
    % 8 - Display the selected corners on the original image
    figure;
    imshow(I); hold on;
    plot(selectedCorners(:,1), selectedCorners(:,2), 'r*', 'MarkerSize', 10);
    titleName = sprintf('ANMS Corner Detection - %d Interest Points', ...
        size(selectedCorners,1));
    title(titleName);
    saveas(gcf, [titleName, '.png']);
    hold off;
    % Display all Harris corners on the original image
    figure;
    imshow(I); hold on;
    plot(sortedLocations(:,1), sortedLocations(:,2), 'g*', 'MarkerSize', 3);
    titleName = sprintf('Harris Corner Detection - %d Interest Points', ...
        size(sortedLocations,1));
    title(titleName);
    saveas(gcf, [titleName, '.png']);
    hold off;
    % 9 - Visualize the difference between Harris corners and ANMS corners
    figure;
    % Display N strongest Harris corners
    subplot(2, 1, 1);
    imshow(I); hold on;
    strongHarrisLoc = sortedLocations(1:N,:);
    plot(strongHarrisLoc(:,1), strongHarrisLoc(:,2), 'g*', 'MarkerSize', 10);
    title(sprintf('Harris Corners - %d',size(strongHarrisLoc, 1)));
    hold off;
    % Display ANMS corners
    subplot(2, 1, 2);
    imshow(I); hold on;
    plot(selectedCorners(:,1), selectedCorners(:,2), 'r*', 'MarkerSize', 10);
    title(sprintf('ANMS Corners - %d', size(selectedCorners,1)));
    hold off;
    sgtitle("Harris corners vs ANMS corners"); % Composite title
    saveas(gcf, "Harris corners vs ANMS corners.png");
end

