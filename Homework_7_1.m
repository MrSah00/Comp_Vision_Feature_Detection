%% HW 7.1- Part 1- Modify SURF feature matching to match Harris corners
% Use Harris algorithm for corner detection
% Use SURF feature for feature descriptor creation and matching points
I01 = imread("L01 greatvalley.jpg");
I02 = imread("L07 greatvalley1.jpg");

% Resize images to same width before determining corners
% Harris features are not scale invariant so images need to be scaled first
targetWidth = 1000;
I01 = imresize(I01, targetWidth / size(I01, 2));
I02 = imresize(I02, targetWidth / size(I02, 2));

% Convert images to grayscale for Harris corner determination
grayI01 = im2gray(I01);
grayI02 = im2gray(I02);

% Detect corner through Harris
cornersI01 = detectHarrisFeatures(grayI01);
cornersI02 = detectHarrisFeatures(grayI02);

% Extract feature points and their descriptors for the detected corners
% Use SURF for feature description
[features01, valid_points01] = extractFeatures(grayI01, cornersI01, ...
    'Method', 'SURF');
[features02, valid_points02] = extractFeatures(grayI02, cornersI02, ...
    'Method', 'SURF');

% Find matching index pairs
indexPairs01 = matchFeatures(features01, features02);
matchedPoints01 = valid_points01(indexPairs01(:, 1), :);
matchedPoints02 = valid_points02(indexPairs01(:, 2), :);

% Visualize matched points on the images using Harris + SURF
figure;
showMatchedFeatures(I01, I02, matchedPoints01, matchedPoints02, 'montage');
titleName = sprintf('Matched Points - Harris + SURF - %d Matches', ...
    size(matchedPoints01, 1));
title(titleName);
saveas(gcf, [titleName, '.png']);


%% HW 7.1- Part 2- Run Harris, SURF, ORB Features algorithm on the 3 images
% These runs will be on the pure algorithm and not on combinations
% Outcome will be a feature match of pairs of images as the results

% Reading original images
I1 = imread("L01 greatvalley.jpg");
I2 = imread("L07 greatvalley1.jpg");
I3 = imread("L07 greatvalley2.jpg");

% Notice that images are of different sizes and different aspect ratio
% Finding original image sizes for aspect ratio calc
sizeI1 = size(I1);
sizeI2 = size(I2);
sizeI3 = size(I3);

harrisFeatures(I1, I2, I3, sizeI1, sizeI2, sizeI3);
surfFeatures(I1, I2, I3, sizeI1, sizeI2, sizeI3);
orbFeatures(I1, I2, I3, sizeI1, sizeI2, sizeI3);

function harrisFeatures(I1, I2, I3, sizeI1, sizeI2, sizeI3)
    % Calculate the scale factors for resizing images to width of 1000 px
    targetWidth = 1000; % intermediate pixel size selected among images
    scaleFactor1 = targetWidth / sizeI1(2);
    scaleFactor2 = targetWidth / sizeI2(2);
    scaleFactor3 = targetWidth / sizeI3(2);
    I1_resize = imresize(I1, scaleFactor1);
    I2_resize = imresize(I2, scaleFactor2);
    I3_resize = imresize(I3, scaleFactor3);
    
    % Convert images to grayscale
    grayI1 = im2gray(I1_resize);
    grayI2 = im2gray(I2_resize);
    grayI3 = im2gray(I3_resize);
    
    % Detect Harris corners in each grayscale image
    cornersI1 = detectHarrisFeatures(grayI1);
    cornersI2 = detectHarrisFeatures(grayI2);
    cornersI3 = detectHarrisFeatures(grayI3);
    
    % Extract feature points and their descriptors
    [featuresI1, validCornersI1] = extractFeatures(grayI1, cornersI1);
    [featuresI2, validCornersI2] = extractFeatures(grayI2, cornersI2);
    [featuresI3, validCornersI3] = extractFeatures(grayI3, cornersI3);
    
    % Match features between a pair of images
    % Match features between the first two images
    indexPairs12 = matchFeatures(featuresI1, featuresI2);
    matchedPoints1 = validCornersI1(indexPairs12(:, 1), :);
    matchedPoints2 = validCornersI2(indexPairs12(:, 2), :);
    
    % Match features between the second and third images
    indexPairs23 = matchFeatures(featuresI2, featuresI3);
    matchedPoints3 = validCornersI2(indexPairs23(:, 1), :);
    matchedPoints4 = validCornersI3(indexPairs23(:, 2), :);
    
    % Match features between the first and third images
    indexPairs13 = matchFeatures(featuresI1, featuresI3);
    matchedPoints5 = validCornersI1(indexPairs13(:, 1), :);
    matchedPoints6 = validCornersI3(indexPairs13(:, 2), :);

    % Visualize matched features between a pair of images
    % Visualize matched features between the first and second images
    figure;
    showMatchedFeatures(I1_resize, I2_resize, matchedPoints1, matchedPoints2, 'montage');
    titlestring = sprintf('Harris Features - %d Matched Pts between Image 1 and Image 2', size(matchedPoints1,1));
    title(titlestring);
    saveas(gcf, [titlestring,'.png']);

    % Visualize matched features between the second and third images
    figure;
    showMatchedFeatures(I2_resize, I3_resize, matchedPoints3, matchedPoints4, 'montage');
    titlestring = sprintf('Harris Features - %d Matched Pts between Image 2 and Image 3', size(matchedPoints3,1));
    title(titlestring);
    saveas(gcf, [titlestring,'.png']);

    % Visualize matched features between the first and third images
    figure;
    showMatchedFeatures(I1_resize, I3_resize, matchedPoints5, matchedPoints6, 'montage');
    titlestring = sprintf('Harris Features - %d Matched Pts between Image 1 and Image 3', size(matchedPoints5,1));
    title(titlestring);
    saveas(gcf, [titlestring,'.png']);
end

function surfFeatures(I1, I2, I3, sizeI1, sizeI2, sizeI3)
    % Convert Images to grayscale
    gray_I1 = im2gray(I1);
    gray_I2 = im2gray(I2);
    gray_I3 = im2gray(I3);

    % Detect SURF points
    surf_pts1 = detectSURFFeatures(gray_I1);
    surf_pts2 = detectSURFFeatures(gray_I2);
    surf_pts3 = detectSURFFeatures(gray_I3);

    % Detect SURF Features from points
    [surf_feature1, surf_vp1] = extractFeatures(gray_I1, surf_pts1);
    [surf_feature2, surf_vp2] = extractFeatures(gray_I2, surf_pts2);
    [surf_feature3, surf_vp3] = extractFeatures(gray_I3, surf_pts3);

    % Find matching index pairs
    % matching points between image 1 and image 2
    surf_indexPairs12 = matchFeatures(surf_feature1, surf_feature2);
    surf_mPoints1 = surf_vp1(surf_indexPairs12(:,1),:);
    surf_mPoints2 = surf_vp2(surf_indexPairs12(:,2),:);
    % matching points between image 2 and image 3
    surf_indexPairs23 = matchFeatures(surf_feature2, surf_feature3);
    surf_mPoints3 = surf_vp2(surf_indexPairs23(:,1),:);
    surf_mPoints4 = surf_vp3(surf_indexPairs23(:,2),:);
    % matching points between image 1 and image 3
    surf_indexPairs13 = matchFeatures(surf_feature1, surf_feature3);
    surf_mPoints5 = surf_vp1(surf_indexPairs13(:,1),:);
    surf_mPoints6 = surf_vp3(surf_indexPairs13(:,2),:);
    
    % Images are of different sizes, we resize them to same size for display
    % We choose to keep all images to 1000 px width
    targetWidth = 1000; % intermediate pixel size selected among images
    scaleFactor1 = targetWidth / sizeI1(2);
    scaleFactor2 = targetWidth / sizeI2(2);
    scaleFactor3 = targetWidth / sizeI3(2);
    I1_disp = imresize(I1, scaleFactor1);
    I2_disp = imresize(I2, scaleFactor2);
    I3_disp = imresize(I3, scaleFactor3);
    
    % Calc the scale between the coordinates of I1_disp and I1
    disp_scale1 = [size(I1_disp, 1) size(I1_disp, 2)] ./ [size(I1, 1) size(I1, 2)];
    disp_scale2 = [size(I2_disp, 1) size(I2_disp, 2)] ./ [size(I2, 1) size(I2, 2)];
    disp_scale3 = [size(I3_disp, 1) size(I3_disp, 2)] ./ [size(I3, 1) size(I3, 2)];

    % Scaling the matched points locations as per display scale
    newLocations1 = surf_mPoints1.Location .* [disp_scale1(2), disp_scale1(1)];
    newLocations2 = surf_mPoints2.Location .* [disp_scale2(2), disp_scale2(1)];
    newLocations3 = surf_mPoints3.Location .* [disp_scale2(2), disp_scale2(1)];
    newLocations4 = surf_mPoints4.Location .* [disp_scale3(2), disp_scale3(1)];
    newLocations5 = surf_mPoints5.Location .* [disp_scale1(2), disp_scale1(1)];
    newLocations6 = surf_mPoints6.Location .* [disp_scale3(2), disp_scale3(1)];

    % Creating new corner points based on new locations
    new_surf_mp1 = SURFPoints(newLocations1);
    new_surf_mp2 = SURFPoints(newLocations2);
    new_surf_mp3 = SURFPoints(newLocations3);
    new_surf_mp4 = SURFPoints(newLocations4);
    new_surf_mp5 = SURFPoints(newLocations5);
    new_surf_mp6 = SURFPoints(newLocations6);

    % Visualize matched features between a pair of images
    % Visualize matched features between the first and second images
    figure;
    showMatchedFeatures(I1_disp, I2_disp, new_surf_mp1, new_surf_mp2, 'montage');
    titlestring = sprintf('SURF Features - %d Matched Pts between Image 1 and Image 2', size(new_surf_mp1,1));
    title(titlestring);
    saveas(gcf, [titlestring,'.png']);
    
    % Visualize matched features between the second and third images
    figure;
    showMatchedFeatures(I2_disp, I3_disp, new_surf_mp3, new_surf_mp4, 'montage');
    titlestring = sprintf('SURF Features - %d Matched Pts between Image 2 and Image 3', size(new_surf_mp3,1));
    title(titlestring);
    saveas(gcf, [titlestring,'.png']);
    
    % Visualize matched features between the first and third images
    figure;
    showMatchedFeatures(I1_disp, I3_disp, new_surf_mp5, new_surf_mp6, 'montage');
    titlestring = sprintf('SURF Features - %d Matched Pts between Image 1 and Image 3', size(new_surf_mp5,1));
    title(titlestring);
    saveas(gcf, [titlestring,'.png']);
end

function orbFeatures(I1, I2, I3, sizeI1, sizeI2, sizeI3)
    % Convert Images to grayscale
    gray_I1 = im2gray(I1);
    gray_I2 = im2gray(I2);
    gray_I3 = im2gray(I3);

    % Detect SURF points
    orb_pts1 = detectORBFeatures(gray_I1);
    orb_pts2 = detectORBFeatures(gray_I2);
    orb_pts3 = detectORBFeatures(gray_I3);

    % As the number of features exceed MATLAB memory capacity of 5 Gb
    % Keeping only the 30000 strongest features from each image
    orb_pts1 = selectStrongest(orb_pts1, 30000);
    orb_pts2 = selectStrongest(orb_pts2, 30000);
    orb_pts3 = selectStrongest(orb_pts3, 30000);
   
    % Detect SURF Features from points
    [orb_feature1, orb_vp1] = extractFeatures(gray_I1, orb_pts1);
    [orb_feature2, orb_vp2] = extractFeatures(gray_I2, orb_pts2);
    [orb_feature3, orb_vp3] = extractFeatures(gray_I3, orb_pts3);

    % Find matching index pairs between pair of images
    % matching points between image 1 and image 2
    orb_indexPairs12 = matchFeatures(orb_feature1, orb_feature2);
    orb_mPoints1 = orb_vp1(orb_indexPairs12(:,1),:);
    orb_mPoints2 = orb_vp2(orb_indexPairs12(:,2),:);
    % matching points between image 2 and image 3
    orb_indexPairs23 = matchFeatures(orb_feature2, orb_feature3);
    orb_mPoints3 = orb_vp2(orb_indexPairs23(:,1),:);
    orb_mPoints4 = orb_vp3(orb_indexPairs23(:,2),:);
    % matching points between image 1 and image 3
    orb_indexPairs13 = matchFeatures(orb_feature1, orb_feature3);
    orb_mPoints5 = orb_vp1(orb_indexPairs13(:,1),:);
    orb_mPoints6 = orb_vp3(orb_indexPairs13(:,2),:);
    
    % Images are of different sizes, we resize them to same size for display
    % We choose to keep all images to 1000 px width
    targetWidth = 1000; % intermediate pixel size selected among images
    scaleFactor1 = targetWidth / sizeI1(2);
    scaleFactor2 = targetWidth / sizeI2(2);
    scaleFactor3 = targetWidth / sizeI3(2);
    I1_disp = imresize(I1, scaleFactor1);
    I2_disp = imresize(I2, scaleFactor2);
    I3_disp = imresize(I3, scaleFactor3);
    
    % Calc the scale between the coordinates of I1_disp and I1
    disp_scale1 = [size(I1_disp, 1) size(I1_disp, 2)] ./ [size(I1, 1) size(I1, 2)];
    disp_scale2 = [size(I2_disp, 1) size(I2_disp, 2)] ./ [size(I2, 1) size(I2, 2)];
    disp_scale3 = [size(I3_disp, 1) size(I3_disp, 2)] ./ [size(I3, 1) size(I3, 2)];

    % Scaling the matched points locations as per display scale
    newLocations1 = orb_mPoints1.Location .* [disp_scale1(2), disp_scale1(1)];
    newLocations2 = orb_mPoints2.Location .* [disp_scale2(2), disp_scale2(1)];
    newLocations3 = orb_mPoints3.Location .* [disp_scale2(2), disp_scale2(1)];
    newLocations4 = orb_mPoints4.Location .* [disp_scale3(2), disp_scale3(1)];
    newLocations5 = orb_mPoints5.Location .* [disp_scale1(2), disp_scale1(1)];
    newLocations6 = orb_mPoints6.Location .* [disp_scale3(2), disp_scale3(1)];

    % Creating new corner points based on new locations
    new_orb_mp1 = ORBPoints(newLocations1);
    new_orb_mp2 = ORBPoints(newLocations2);
    new_orb_mp3 = ORBPoints(newLocations3);
    new_orb_mp4 = ORBPoints(newLocations4);
    new_orb_mp5 = ORBPoints(newLocations5);
    new_orb_mp6 = ORBPoints(newLocations6);

    % Visualize matchedpoints between a pair of images
    % Visualize matched features between the first and second images
    figure;
    showMatchedFeatures(I1_disp, I2_disp, new_orb_mp1, new_orb_mp2, 'montage');
    titlestring = sprintf('ORB Features - %d Matched Pts between Image 1 and Image 2', size(new_orb_mp1,1));
    title(titlestring);
    saveas(gcf, [titlestring,'.png']);
    
    % Visualize matched features between the second and third images
    figure;
    showMatchedFeatures(I2_disp, I3_disp, new_orb_mp3, new_orb_mp4, 'montage');
    titlestring = sprintf('ORB Features - %d Matched Pts between Image 2 and Image 3', size(new_orb_mp3,1));
    title(titlestring);
    saveas(gcf, [titlestring,'.png']);
    
    % Visualize matched features between the first and third images
    figure;
    showMatchedFeatures(I1_disp, I3_disp, new_orb_mp5, new_orb_mp6, 'montage');
    titlestring = sprintf('ORB Features - %d Matched Pts between Image 1 and Image 3', size(new_orb_mp5,1));
    title(titlestring);
    saveas(gcf, [titlestring,'.png']);
end

